#pragma once

#include "ggml.h"

struct ggml_graph_node_properties {
    void * node_address;
    ggml_op   node_op;
    ggml_type type;
    void * view_src;
    size_t view_offs;
    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];
    void * src_address[GGML_MAX_SRC];
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
};

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        // Destructors must not throw; clear any sticky error instead of aborting.
        if (instance != nullptr) {
            if (cudaGraphExecDestroy(instance) != cudaSuccess) {
                cudaGetLastError();
            }
        }
        if (graph != nullptr) {
            if (cudaGraphDestroy(graph) != cudaSuccess) {
                cudaGetLastError();
            }
        }
        if (dest_ptrs_d != nullptr) {
            if (cudaFree(dest_ptrs_d) != cudaSuccess) {
                cudaGetLastError();
            }
        }
    }
    uint64_t uid = 0;
    int64_t last_used_time = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t instance = nullptr;
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    std::vector<cudaKernelNodeParams> params;
    bool disable_due_to_gpu_arch = false;
    bool disable_due_to_too_many_updates = false;
    bool disable_due_to_failed_graph_capture = false;
    int number_consecutive_updates = 0;
    std::vector<ggml_graph_node_properties> ggml_graph_properties;
    bool use_cpy_indirection = false;
    std::vector<char *> cpy_dest_ptrs;
    char ** dest_ptrs_d = nullptr;
    int dest_ptrs_size = 0;
    // Index to allow each cpy kernel to be aware of it's position within the graph
    // relative to other cpy nodes.
    int graph_cpynode_index = -1;
#endif
};

