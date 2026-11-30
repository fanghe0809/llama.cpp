// Each split ggml-hip computes is cut into runs: what libhipep_backend compiles runs by its code, the rest - and a
// run whose code is not ready or fails - by ggml-hip.
//
// environment: GGML_HIP_HIPEP=0 turns it off; HIPEP_BACKEND_WAIT=1 compiles on the calling thread;
// HIPEP_BACKEND_LOG=1 says how each split is cut, what runs each run and why - again when that changes -, what is
// compiled when the context is made, and a summary; HIPEP_BACKEND_PROFILE=1 says where the time went;
// HIPEP_BACKEND_PRECOMPILE=0 compiles at the first step, not when the context is made;
// HIPEP_BACKEND_MIN_COVERAGE (default 0.5) and HIPEP_BACKEND_MIN_RUN_NODES (default 8): a split cut into runs
// is left wholly to ggml-hip when the compiled runs cover less, or are smaller on average (0 turns the check off).
// the library's own: HIPEP_BACKEND_CACHE, HIPEP_BACKEND_OPS, HIPEP_BACKEND_COMPILE=0.

#include "hipep.h"

#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "split-desc.h"

#include <hip/hip_runtime_api.h>
#include <hipep_backend.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static bool hipep_env(const char * name, bool otherwise) {
    const char * value = std::getenv(name);
    if (value == nullptr || *value == 0) {
        return otherwise;
    }
    return std::strcmp(value, "0") != 0;
}

static double hipep_env_number(const char * name, double otherwise) {
    const char * value = std::getenv(name);
    if (value == nullptr || *value == 0) {
        return otherwise;
    }
    char *       end    = nullptr;
    const double number = std::strtod(value, &end);
    return end == value ? otherwise : number;
}

// the environment, read once
struct hipep_options {
    bool enabled    = hipep_env("GGML_HIP_HIPEP", true);
    bool wait       = hipep_env("HIPEP_BACKEND_WAIT", false);
    bool log        = hipep_env("HIPEP_BACKEND_LOG", false);
    bool profile    = hipep_env("HIPEP_BACKEND_PROFILE", false);
    bool precompile = hipep_env("HIPEP_BACKEND_PRECOMPILE", true);
    // a mixed split goes wholly to ggml-hip when the compiled runs cover less than min_coverage of its nodes
    // (0..1), or average fewer than min_run_nodes nodes
    double min_coverage = hipep_env_number("HIPEP_BACKEND_MIN_COVERAGE", 0.5);
    int    min_run_nodes = (int) hipep_env_number("HIPEP_BACKEND_MIN_RUN_NODES", 8);
};

static const hipep_options & hipep_opts() {
    static const hipep_options options;
    return options;
}

// the library's context of a device, opened when first needed and closed with its last backend: nothing of it
// runs when the process tears HIP down
struct hipep_device {
    std::mutex          mutex;
    hipep_backend_ctx * sdk      = nullptr;
    bool                opened   = false;
    int                 backends = 0;
};

static hipep_device & hipep_device_of(int device) {
    static hipep_device devices[GGML_CUDA_MAX_DEVICES];
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    return devices[device];
}

static hipep_backend_ctx * hipep_open(int device) {
    hipep_device &              d = hipep_device_of(device);
    std::lock_guard<std::mutex> lock(d.mutex);
    if (!d.opened) {
        d.opened = true;
        if (hipep_backend_abi_version() != HIPEP_BACKEND_ABI_VERSION) {
            GGML_LOG_ERROR("%s: libhipep_backend is of ABI %d, not %d: ggml-hip runs every split\n", __func__,
                           hipep_backend_abi_version(), HIPEP_BACKEND_ABI_VERSION);
        } else {
            d.sdk = hipep_backend_open(device, nullptr);
            if (d.sdk == nullptr) {
                GGML_LOG_ERROR("%s: %s: ggml-hip runs every split\n", __func__, hipep_backend_last_error(nullptr));
            }
        }
    }
    return d.sdk;
}

// a run of a split's nodes, the graph's nodes [begin, end): what the library compiles, or what it does not
struct hipep_segment {
    int                  begin    = 0;
    int                  end      = 0;
    bool                 compiled = false;
    // compiled: its nodes and what it hands on, the tensors it reads, its code
    hipep_split_nodes    split;
    hipep_split_tensors  tensors;
    std::vector<void *>  data;
    hipep_backend_code * code   = nullptr;
    // compiling asked for, or the code cannot be had or failed: the library is not asked again
    bool                 asked  = false;
    bool                 failed = false;
    std::string          ops;

    // why ggml-hip runs it: what the library does not compile of it (logging), or why it has no code
    std::string                why;
    std::map<std::string, int> unsupported;  // logging: what the library does not compile of it (hipep_node_text)
    std::string                said;         // what the log said of it last
};

// a split as cut before, and what told it apart
struct hipep_memo {
    int                        id    = 0;  // its number in the log, from 1
    int64_t                    steps = 0;
    std::vector<uintptr_t>     fingerprint;
    std::vector<hipep_segment> segments;
    std::string                said;  // what the log said of it last
};

struct hipep_profile {
    int64_t runs    = 0;
    double  seconds = 0;
};

// a ggml-hip backend's
struct hipep_state {
    int                 device = 0;
    hipep_backend_ctx * sdk    = nullptr;

    std::unordered_map<const ggml_cgraph *, hipep_memo> memos;

    // splits cut into runs, and runs by compiled code and by ggml-hip; splits ggml-hip runs wholly; cuts
    int64_t splits = 0, compiled = 0, fallback = 0, left = 0, cuts = 0;
    double  wait_seconds = 0, run_seconds = 0, fallback_seconds = 0, collect_seconds = 0;
    std::map<std::string, hipep_profile> profile;
};

static hipep_state * hipep_state_of(int device, void ** state) {
    if (*state == nullptr) {
        auto * s   = new hipep_state;
        s->device  = device;
        s->sdk     = hipep_open(device);
        hipep_device &              d = hipep_device_of(device);
        std::lock_guard<std::mutex> lock(d.mutex);
        ++d.backends;
        *state = s;
    }
    return static_cast<hipep_state *>(*state);
}

bool ggml_cuda_hipep_enabled() {
    return hipep_opts().enabled;
}

bool ggml_cuda_hipep_reads_split_outputs() {
    return true;
}

void ggml_cuda_hipep_free(void * state) {
    auto * s = static_cast<hipep_state *>(state);
    if (s == nullptr) {
        return;
    }
    if (hipep_opts().log || hipep_opts().profile) {
        fprintf(stderr,
                "ggml-hip/hip-ep: %s%d: %zu splits, cut %lld times; computed %lld times cut into runs (%lld runs by "
                "compiled code, %lld by ggml-hip) and %lld times wholly by ggml-hip; collecting %.3f s, waiting %.3f "
                "s, compiled %.3f s, ggml-hip %.3f s\n",
                GGML_CUDA_NAME, s->device, s->memos.size(), (long long) s->cuts, (long long) s->splits,
                (long long) s->compiled, (long long) s->fallback, (long long) s->left, s->collect_seconds,
                s->wait_seconds, s->run_seconds, s->fallback_seconds);
    }
    if (hipep_opts().profile) {
        std::vector<std::pair<std::string, hipep_profile>> rows(s->profile.begin(), s->profile.end());
        std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.seconds > b.second.seconds; });
        for (const auto & [what, p] : rows) {
            fprintf(stderr, "ggml-hip/hip-ep profile: %7lld runs %8.3f s %8.1f us/run  %s\n", (long long) p.runs,
                    p.seconds, 1e6 * p.seconds / std::max<int64_t>(p.runs, 1), what.c_str());
        }
    }
    {
        hipep_device &              d = hipep_device_of(s->device);
        std::lock_guard<std::mutex> lock(d.mutex);
        if (--d.backends == 0 && d.sdk != nullptr) {
            hipep_backend_close(d.sdk);
            d.sdk    = nullptr;
            d.opened = false;
        }
    }
    delete s;
}

// the split as it is now: what tells it from another
static std::vector<uintptr_t> hipep_fingerprint(const ggml_cgraph & split) {
    std::vector<uintptr_t> fingerprint;
    fingerprint.reserve(static_cast<size_t>(split.n_nodes) * 16);
    for (int i = 0; i < split.n_nodes; ++i) {
        const ggml_tensor * node = split.nodes[i];
        for (uintptr_t word : { reinterpret_cast<uintptr_t>(node), reinterpret_cast<uintptr_t>(node->data),
                                static_cast<uintptr_t>(node->op), static_cast<uintptr_t>(node->flags) }) {
            fingerprint.push_back(word);
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            fingerprint.push_back(static_cast<uintptr_t>(node->ne[d]));
            fingerprint.push_back(static_cast<uintptr_t>(node->nb[d]));
        }
        for (const ggml_tensor * src : node->src) {
            if (src != nullptr) {
                fingerprint.push_back(reinterpret_cast<uintptr_t>(src));
                fingerprint.push_back(reinterpret_cast<uintptr_t>(src->data));
            }
        }
    }
    return fingerprint;
}

static bool hipep_is_view(const ggml_tensor * node) {
    return node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
           node->op == GGML_OP_TRANSPOSE;
}

static std::string hipep_ops_of(const hipep_split_nodes & split) {
    std::map<std::string, int> ops;
    for (const ggml_tensor * node : split.nodes) {
        if (!hipep_is_view(node)) {
            ++ops[ggml_op_desc(node)];
        }
    }
    std::string text;
    for (const auto & [op, n] : ops) {
        text += (text.empty() ? "" : " ") + op + (n > 1 ? "x" + std::to_string(n) : "");
    }
    return text;
}

// "A x2, B": each with how many there are
static std::string hipep_counted(const std::map<std::string, int> & counts) {
    std::string text;
    for (const auto & [what, n] : counts) {
        text += (text.empty() ? "" : ", ") + what + (n > 1 ? " x" + std::to_string(n) : "");
    }
    return text;
}

// a node as what the library compiles or not goes by: "MUL_MAT(q8_0,f32)->f32", its operation, its sources' types
// and its own
static std::string hipep_node_text(const ggml_tensor * node) {
    std::string text  = std::string(ggml_op_desc(node)) + "(";
    bool        first = true;
    for (const ggml_tensor * src : node->src) {
        if (src != nullptr) {
            text += (first ? "" : ",") + std::string(ggml_type_name(src->type));
            first = false;
        }
    }
    return text + ")->" + ggml_type_name(node->type);
}

// where nodes [begin, end) of `graph` are in the model: the names of the first and the last it computes
static std::string hipep_names_of(const ggml_cgraph & graph, int begin, int end) {
    const char * first = nullptr;
    const char * last  = nullptr;
    for (int i = begin; i < end; ++i) {
        const ggml_tensor * node = graph.nodes[i];
        if (!hipep_is_view(node) && node->name[0] != 0) {
            first = first == nullptr ? node->name : first;
            last  = node->name;
        }
    }
    if (first == nullptr) {
        return "";
    }
    return first == last ? std::string(first) : std::string(first) + " .. " + last;
}

// a split in the log, or one of its runs: "ROCm0 split 3", "ROCm0 split 3 run 2/5"
static std::string hipep_label(int device, int split, size_t run = 0, size_t runs = 0) {
    std::string label = GGML_CUDA_NAME + std::to_string(device) + " split " + std::to_string(split);
    if (run > 0) {
        label += " run " + std::to_string(run) + "/" + std::to_string(runs);
    }
    return label;
}

static hipep_segment hipep_make_segment(int begin, int end, bool compiled) {
    hipep_segment segment;
    segment.begin    = begin;
    segment.end      = end;
    segment.compiled = compiled;
    return segment;
}

// nodes [begin, end) of `graph` as a graph of their own (ggml_graph_view, which ggml-base does not export)
static ggml_cgraph hipep_subgraph(ggml_cgraph * graph, int begin, int end) {
    ggml_cgraph view = *graph;
    view.size        = 0;
    view.n_nodes     = end - begin;
    view.n_leafs     = 0;
    view.nodes       = graph->nodes + begin;
    view.grads       = nullptr;
    view.grad_accs   = nullptr;
    view.leafs       = nullptr;
    view.uid         = 0;
    view.from_sched  = false;
    return view;
}

// the split cut into runs of what the library compiles and what it does not. a view goes with the run it is
// in. a compiled run hands on what the split does and what a later run reads
static std::vector<hipep_segment> hipep_segments_of(hipep_backend_ctx * sdk, const ggml_cgraph & graph) {
    std::vector<hipep_segment> segments;
    const hipep_split_nodes    whole = hipep_split_nodes_of(graph);
    if (sdk == nullptr || !whole.computable || whole.nodes.empty()) {
        segments.push_back(hipep_make_segment(0, graph.n_nodes, false));
        segments.back().why = sdk == nullptr    ? "libhipep_backend is not open" :
                              !whole.computable ? "a node reads one of no elements" :
                                                  "it computes nothing";
        return segments;
    }
    std::unordered_map<const ggml_tensor *, bool> exported;
    for (size_t i = 0; i < whole.nodes.size(); ++i) {
        exported.emplace(whole.nodes[i], whole.exported[i]);
    }
    // per node: compiled (1) or not (0); a view, or a node nothing computes (-1), goes with the run it is in
    std::vector<int> kinds(graph.n_nodes, -1);
    for (int i = 0; i < graph.n_nodes; ++i) {
        const ggml_tensor * node = graph.nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !hipep_is_view(node)) {
            hipep_split_tensors op;
            hipep_collect_op(node, op);
            const hipep_backend_split_desc desc = op.desc();
            kinds[i]                            = hipep_backend_supports(sdk, &desc) != 0 ? 1 : 0;
        }
    }
    auto first = std::find_if(kinds.begin(), kinds.end(), [](int kind) { return kind != -1; });
    int  kind  = first == kinds.end() ? 0 : *first;
    for (int i = 0; i < graph.n_nodes; ++i) {
        kind = kinds[i] == -1 ? kind : kinds[i];
        if (segments.empty() || segments.back().compiled != (kind == 1)) {
            segments.push_back(hipep_make_segment(i, i + 1, kind == 1));
        }
        segments.back().end = i + 1;
    }
    // what the runs after each one read
    std::unordered_set<const ggml_tensor *> read_after;
    for (size_t s = segments.size(); s-- > 0;) {
        hipep_segment & segment = segments[s];
        if (segment.compiled) {
            for (int i = segment.begin; i < segment.end; ++i) {
                const ggml_tensor * node  = graph.nodes[i];
                auto                found = exported.find(node);
                if (found == exported.end()) {
                    continue;
                }
                segment.split.nodes.push_back(node);
                segment.split.exported.push_back(found->second || (!hipep_is_view(node) && read_after.count(node) != 0));
            }
            segment.failed = segment.split.nodes.empty() || !hipep_collect_split(segment.split, segment.tensors);
            if (segment.failed) {
                segment.why =
                    segment.split.nodes.empty() ? "it computes nothing" : "it reads a node before it computes it";
            }
            segment.data.resize(segment.tensors.tensors.size());
            if (hipep_opts().profile || hipep_opts().log) {
                segment.ops = hipep_ops_of(segment.split);
            }
        } else if (hipep_opts().log) {
            for (int i = segment.begin; i < segment.end; ++i) {
                if (kinds[i] == 0) {
                    ++segment.unsupported[hipep_node_text(graph.nodes[i])];
                }
            }
            segment.why = "hip-ep does not compile " + hipep_counted(segment.unsupported);
        }
        for (int i = segment.begin; i < segment.end; ++i) {
            for (const ggml_tensor * src : graph.nodes[i]->src) {
                if (src != nullptr) {
                    read_after.insert(src);
                    if (src->view_src != nullptr) {
                        read_after.insert(src->view_src);
                    }
                }
            }
        }
    }
    return segments;
}

// whether the split is worth running by its segments. a split cut into many small compiled runs pays a stream sync
// at each of them and loses HIP graphs: when the compiled runs cover too little, or are too small, ggml-hip runs
// the whole split. a wholly compiled split always is
struct hipep_coverage {
    int64_t total = 0, compiled_nodes = 0, compiled_runs = 0;
    bool    worth = false;
};

static hipep_coverage hipep_coverage_of(const std::vector<hipep_segment> & segments) {
    hipep_coverage c;
    for (const hipep_segment & segment : segments) {
        const int64_t n = segment.end - segment.begin;
        c.total += n;
        if (segment.compiled && !segment.failed) {
            c.compiled_nodes += n;
            ++c.compiled_runs;
        }
    }
    const hipep_options & o = hipep_opts();
    c.worth                 = c.compiled_runs > 0 &&
              (c.compiled_runs == (int64_t) segments.size() ||
               (c.compiled_nodes >= o.min_coverage * (double) c.total &&
                c.compiled_nodes >= (int64_t) o.min_run_nodes * c.compiled_runs));
    return c;
}

// why ggml-hip runs the whole split: the library compiles none of it, what it compiles has no code, or what it
// compiles covers too little of it or is cut too small
static std::string hipep_why_left(const hipep_coverage & c, const std::vector<hipep_segment> & segments) {
    std::string why;
    if (c.compiled_runs == 0) {
        std::vector<std::string> whys;
        for (const hipep_segment & segment : segments) {
            if (segment.compiled && !segment.why.empty() &&
                std::find(whys.begin(), whys.end(), segment.why) == whys.end()) {
                whys.push_back(segment.why);
            }
        }
        for (const std::string & w : whys) {
            why += (why.empty() ? "" : "; ") + w;
        }
        if (why.empty()) {
            // a split not cut says why; what the library does not compile, the run does
            why = segments.size() == 1 && segments[0].unsupported.empty() && !segments[0].why.empty() ?
                      segments[0].why :
                      "hip-ep compiles none of it";
        }
        return why;
    }
    const hipep_options & o = hipep_opts();
    char                  text[192];
    if (c.compiled_nodes < o.min_coverage * (double) c.total) {
        snprintf(text, sizeof(text), "hip-ep compiles %lld of its %lld nodes, under HIPEP_BACKEND_MIN_COVERAGE %g",
                 (long long) c.compiled_nodes, (long long) c.total, o.min_coverage);
        why = text;
    }
    if (c.compiled_nodes < (int64_t) o.min_run_nodes * c.compiled_runs) {
        snprintf(text, sizeof(text),
                 "its %lld runs hip-ep compiles average %.1f nodes, under HIPEP_BACKEND_MIN_RUN_NODES %d",
                 (long long) c.compiled_runs, (double) c.compiled_nodes / (double) c.compiled_runs, o.min_run_nodes);
        why += (why.empty() ? "" : "; ") + std::string(text);
    }
    std::map<std::string, int> unsupported;
    for (const hipep_segment & segment : segments) {
        for (const auto & [node, n] : segment.unsupported) {
            unsupported[node] += n;
        }
    }
    if (!unsupported.empty()) {
        why += "; it does not compile " + hipep_counted(unsupported);
    }
    return why;
}

// what the log says of how a split runs: what of it the library compiles, or that ggml-hip runs it all and why
static std::string hipep_said_of(const hipep_coverage & c, const std::vector<hipep_segment> & segments) {
    if (!c.worth) {
        return "ggml-hip runs it all: " + hipep_why_left(c, segments);
    }
    if (c.compiled_runs == (int64_t) segments.size()) {
        return "hip-ep compiles all of it";
    }
    char text[192];
    snprintf(text, sizeof(text),
             "hip-ep compiles %lld of its %lld nodes, in %lld of its %zu runs; ggml-hip runs the rest",
             (long long) c.compiled_nodes, (long long) c.total, (long long) c.compiled_runs, segments.size());
    return text;
}

// a split's memo, numbered for the log when first seen
static hipep_memo & hipep_memo_of(hipep_state * s, const ggml_cgraph * cgraph) {
    hipep_memo & memo = s->memos[cgraph];
    if (memo.id == 0) {
        memo.id = (int) s->memos.size();
    }
    return memo;
}

// a line of the log of a split or a run, when it says something else than it said last
static void hipep_say(std::string & said, const std::string & label, int64_t step, std::string text) {
    if (text != said) {
        fprintf(stderr, "ggml-hip/hip-ep: %s, step %lld: %s\n", label.c_str(), (long long) step, text.c_str());
        said = std::move(text);
    }
}

// a split as cut: its runs, where in the model each is, and what of it the library compiles or why ggml-hip runs it
static void hipep_log_cut(int device, const hipep_memo & memo, const ggml_cgraph & graph, bool again) {
    const size_t runs = memo.segments.size();
    fprintf(stderr, "ggml-hip/hip-ep: %s, step %lld: %d nodes%s, cut into %zu run%s\n",
            hipep_label(device, memo.id).c_str(), (long long) memo.steps, graph.n_nodes, again ? " (changed)" : "",
            runs, runs == 1 ? "" : "s");
    for (size_t r = 0; r < runs; ++r) {
        const hipep_segment & segment = memo.segments[r];
        const std::string nodes = segment.end - segment.begin == 1 ?
                                      "node " + std::to_string(segment.begin) :
                                      "nodes " + std::to_string(segment.begin) + "-" + std::to_string(segment.end - 1);
        const std::string names = hipep_names_of(graph, segment.begin, segment.end);
        const bool        hipep = segment.compiled && !segment.failed;
        fprintf(stderr, "ggml-hip/hip-ep: %s: %s%s%s: %s%s\n", hipep_label(device, memo.id, r + 1, runs).c_str(),
                nodes.c_str(), names.empty() ? "" : ", ", names.c_str(),
                hipep ? "hip-ep compiles " : "ggml-hip: ", (hipep ? segment.ops : segment.why).c_str());
    }
}

// a graph only split - a probe of where a fused op goes - never runs: its splits are not compiled
void ggml_cuda_hipep_precompile(int device, void ** state, ggml_cgraph * cgraph,
                                const ggml_backend_graph_optimize_params * params) {
    if (!hipep_opts().enabled || !hipep_opts().precompile || (params != nullptr && params->split_only)) {
        return;
    }
    hipep_state * s = hipep_state_of(device, state);
    if (s->splits > 0 || s->sdk == nullptr) {
        return;
    }
    const std::vector<hipep_segment> segments = hipep_segments_of(s->sdk, *cgraph);
    const hipep_coverage             coverage = hipep_coverage_of(segments);
    const bool                       log      = hipep_opts().log;
    const int                        split    = log ? hipep_memo_of(s, cgraph).id : 0;
    if (!coverage.worth) {
        if (log) {
            fprintf(stderr, "ggml-hip/hip-ep: %s, reserved: nothing to compile: %s\n",
                    hipep_label(device, split).c_str(), hipep_said_of(coverage, segments).c_str());
        }
        return;  // ggml-hip runs this split: nothing to compile for it
    }
    for (size_t r = 0; r < segments.size(); ++r) {
        const hipep_segment & segment = segments[r];
        if (!segment.compiled || segment.failed) {
            continue;
        }
        const std::string label = log ? hipep_label(device, split, r + 1, segments.size()) + ", reserved" : "";
        const hipep_backend_split_desc desc   = segment.tensors.desc();
        int                            status = HIPEP_BACKEND_STATUS_NOT_COMPILED;
        if (hipep_backend_find(s->sdk, &desc, &status) == nullptr && status == HIPEP_BACKEND_STATUS_NOT_COMPILED) {
            if (log) {
                fprintf(stderr, "ggml-hip/hip-ep: %s: compiling its %d nodes on this thread\n", label.c_str(),
                        segment.end - segment.begin);
            }
            const auto start = std::chrono::steady_clock::now();
            const bool made  = hipep_backend_compile(s->sdk, &desc, /*wait=*/true, nullptr) != nullptr;
            if (log) {
                fprintf(stderr, "ggml-hip/hip-ep: %s: %s in %.1f s%s%s\n", label.c_str(),
                        made ? "compiled" : "not compiled",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                        made ? "" : ": ", made ? "" : hipep_backend_last_error(s->sdk));
            }
        } else if (log) {
            fprintf(stderr, "ggml-hip/hip-ep: %s: %s%s\n", label.c_str(),
                    status == HIPEP_BACKEND_STATUS_READY ? "compiled already" : "no code: ",
                    status == HIPEP_BACKEND_STATUS_READY ? "" : hipep_backend_last_error(s->sdk));
        }
    }
}

// one compiled run, by its code: false when there is none (yet) or it failed
static bool hipep_run_compiled(hipep_state * s, hipep_segment & segment, void * stream, std::string & why) {
    if (segment.code == nullptr && !segment.failed) {
        const hipep_backend_split_desc desc   = segment.tensors.desc();
        int                            status = HIPEP_BACKEND_STATUS_NOT_COMPILED;
        segment.code                          = hipep_backend_find(s->sdk, &desc, &status);
        if (status == HIPEP_BACKEND_STATUS_NOT_COMPILED && !segment.asked) {
            segment.code  = hipep_backend_compile(s->sdk, &desc, hipep_opts().wait, &status);
            segment.asked = true;
        }
        if (segment.code == nullptr) {
            segment.failed = status == HIPEP_BACKEND_STATUS_REFUSED || status == HIPEP_BACKEND_STATUS_INVALID;
            // COMPILING is no error (last_error is empty): ggml-hip runs it until the code is ready
            why = status == HIPEP_BACKEND_STATUS_COMPILING ?
                      std::string("compiling in the background") :
                      std::string(segment.failed ? "no code: " : "") + hipep_backend_last_error(s->sdk);
        }
    }
    if (segment.code == nullptr) {
        return false;
    }
    for (size_t i = 0; i < segment.data.size(); ++i) {
        segment.data[i] = segment.tensors.originals[i]->data;
    }
    // the code runs on the library's own stream, so the caller's work on the tensors is waited for before it. It
    // returns when it is done (ABI 6: outputs and caches written, nothing left on the device), so nothing is
    // waited for after it
    using clock                   = std::chrono::steady_clock;
    const clock::time_point start = clock::now();
    (void) hipStreamSynchronize(static_cast<hipStream_t>(stream));
    s->wait_seconds += std::chrono::duration<double>(clock::now() - start).count();
    if (hipep_backend_run(segment.code, segment.data.data(), nullptr) != 0) {
        // the code ran and failed: never again
        why            = std::string("its code failed: ") + hipep_backend_last_error(s->sdk);
        segment.code   = nullptr;
        segment.failed = true;
        GGML_LOG_ERROR("%s: split of %s: %s\n", __func__, segment.ops.c_str(), why.c_str());
        return false;
    }
    return true;
}

bool ggml_cuda_hipep_graph_compute(int device, void * stream, void ** state, ggml_cgraph * cgraph,
                                   const std::function<void(ggml_cgraph *)> & run_rest) {
    const hipep_options & o = hipep_opts();
    if (!o.enabled) {
        if (o.log) {
            static std::once_flag once;
            std::call_once(
                once, [] { fprintf(stderr, "ggml-hip/hip-ep: off (GGML_HIP_HIPEP=0): ggml-hip runs every split\n"); });
        }
        return false;
    }
    if (cgraph->n_nodes == 0) {
        return false;
    }
    using clock      = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };

    hipep_state * s = hipep_state_of(device, state);
    if (s->sdk == nullptr) {
        ++s->left;  // hipep_open said why
        return false;
    }
    clock::time_point      start       = clock::now();
    std::vector<uintptr_t> fingerprint = hipep_fingerprint(*cgraph);
    hipep_memo &           memo        = hipep_memo_of(s, cgraph);
    ++memo.steps;
    if (memo.fingerprint != fingerprint) {
        const bool again = !memo.fingerprint.empty();
        memo.fingerprint = std::move(fingerprint);
        memo.segments    = hipep_segments_of(s->sdk, *cgraph);
        memo.said.clear();
        ++s->cuts;
        if (o.log) {
            hipep_log_cut(device, memo, *cgraph, again);
        }
    }
    s->collect_seconds += since(start);
    const hipep_coverage coverage = hipep_coverage_of(memo.segments);
    if (o.log) {
        hipep_say(memo.said, hipep_label(device, memo.id), memo.steps, hipep_said_of(coverage, memo.segments));
    }
    if (!coverage.worth) {
        if (!o.log) {
            // once in the process: nothing else would say that hip-ep runs none of a split
            static std::once_flag once;
            std::call_once(once, [&] {
                GGML_LOG_WARN(
                    "ggml-hip/hip-ep: %s: ggml-hip runs all %d nodes of it: %s (HIPEP_BACKEND_LOG=1 says more)\n",
                    hipep_label(device, memo.id).c_str(), cgraph->n_nodes,
                    hipep_why_left(coverage, memo.segments).c_str());
            });
        }
        ++s->left;
        return false;
    }
    ++s->splits;

    const bool timed = o.log || o.profile;
    for (size_t r = 0; r < memo.segments.size(); ++r) {
        hipep_segment & segment = memo.segments[r];
        start                   = clock::now();
        // a run's reason stands until the library gives another
        std::string why         = segment.why;
        const bool  ran         = segment.compiled && hipep_run_compiled(s, segment, stream, why);
        if (!ran) {
            segment.why      = why;
            ggml_cgraph rest = hipep_subgraph(cgraph, segment.begin, segment.end);
            run_rest(&rest);
            if (timed) {
                (void) hipStreamSynchronize(static_cast<hipStream_t>(stream));
            }
        }
        const double seconds = since(start);
        ++(ran ? s->compiled : s->fallback);
        (ran ? s->run_seconds : s->fallback_seconds) += seconds;
        if (o.profile) {
            hipep_profile & p = s->profile[std::string(ran ? "compiled " : "ggml-hip ") +
                                           (segment.compiled ? segment.ops : std::string("(not compiled)"))];
            ++p.runs;
            p.seconds += seconds;
        }
        // what runs a compiled run, when that changes: ggml-hip while its code is compiled, then the code - or
        // ggml-hip for good, when it has none or the code fails
        if (o.log && segment.compiled) {
            hipep_say(segment.said, hipep_label(device, memo.id, r + 1, memo.segments.size()), memo.steps,
                      ran ? "compiled" : "ggml-hip: " + why);
        }
    }
    return true;
}
