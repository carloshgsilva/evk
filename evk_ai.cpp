#include "evk_ai.h"

#include <bit>
#include <stdexcept>
#include <string_view>

namespace evk::ai {
    namespace detail {
        std::vector<uint8_t> load_embedded_shader(std::string_view name);
    }

    static evk::Cmd* g_cmd = nullptr;

    detail::CommandScope::CommandScope(evk::Cmd& cmd) {
        if (g_cmd && g_cmd != &cmd) {
            throw std::logic_error("cannot record AI commands while another AI command is active");
        }

        previous_ = g_cmd;
        g_cmd = &cmd;
    }

    detail::CommandScope::~CommandScope() {
        g_cmd = previous_;
    }

    static evk::Pipeline create_named_compute_pipeline(const char* name) {
        return evk::CreatePipeline({
            .name = name,
            .CS = detail::load_embedded_shader(name),
        });
    }

    evk::Cmd& GetCmd() {
        if (!g_cmd) {
            g_cmd = &evk::CmdBegin(evk::Queue::Graphics);
        }
        return *g_cmd;
    }

    uint64_t SubmitCmd(bool wait) {
        assert(g_cmd);
        uint64_t idx = g_cmd->submit();
        g_cmd = nullptr;
        if (wait) {
            evk::CmdWait(idx);
        }
        return idx;
    }

    struct Pipelines {
        evk::Pipeline flash_attn;
        evk::Pipeline flash_attn_bwd;
        evk::Pipeline mse_loss;
        evk::Pipeline ppo_loss;
        evk::Pipeline cross_entropy;
        evk::Pipeline cross_entropy_count;
        evk::Pipeline cross_entropy_scale;
        evk::Pipeline sgd;
        evk::Pipeline adam;
        evk::Pipeline add;
        evk::Pipeline softmax;
        evk::Pipeline softmax_bwd;
        evk::Pipeline embed;
        evk::Pipeline embed_bwd;
        evk::Pipeline greedy_sample;
        evk::Pipeline swiglu;
        evk::Pipeline causal_depthwise_conv;
        evk::Pipeline attention_cache_append;
        evk::Pipeline position_add;
        evk::Pipeline position_add_bwd;
        evk::Pipeline gated_delta_projected_step;
        evk::Pipeline gated_delta_prepare;
        evk::Pipeline gated_delta_projected[2][6];
        evk::Pipeline gated_delta_projected_bwd_boundaries[2][6];
        evk::Pipeline gated_delta_projected_bwd[2][6];
        evk::Pipeline rope;
        evk::Pipeline rope_bwd;
        evk::Pipeline causal_mask;
        evk::Pipeline relu;
        evk::Pipeline relu_bwd;
        evk::Pipeline conv2d;
        evk::Pipeline conv2d_3x3;
        evk::Pipeline max_pool2d;
        evk::Pipeline upsample2d;
        evk::Pipeline concat;
        evk::Pipeline nchw_to_rgb;
        evk::Pipeline gelu;
        evk::Pipeline gelu_bwd;
        evk::Pipeline scale;
        evk::Pipeline zero;
        evk::Pipeline sum_batch;
        evk::Pipeline rms_norm;
        evk::Pipeline rms_norm_bwd;
        evk::Pipeline matmul_weight_bwd;
        evk::Buffer cross_entropy_accum;
        uint32_t cross_entropy_capacity = 0;
        evk::Buffer flash_scratch;
        uint64_t flash_scratch_elems = 0;
    };
    static std::unique_ptr<Pipelines> pipelines;

    // Generic hash combine function for creating hash keys from multiple values
    template<typename... Types>
    static uint64_t hash_combine(Types... values) {
        uint64_t hash = 14695981039346656037ULL; // FNV offset basis
        ((hash ^= std::hash<Types>{}(values),
          hash *= 1099511628211ULL), ...);
        return hash;
    }

    struct MatMulConfig{
        uint16_t m;
        uint16_t k;
        uint16_t n;
        uint8_t tile_m;
        uint8_t tile_n;
        uint8_t acc_c;
        uint8_t transpose_a;
        uint8_t transpose_b;
        uint8_t fuse_residual;
        uint8_t fuse_gelu;
        uint32_t stride_a;
        uint32_t stride_b;
        uint32_t stride_c;

        operator uint64_t() const {
            return hash_combine(m, k, n, tile_m, tile_n, acc_c, transpose_a,
                                transpose_b, fuse_residual, fuse_gelu, stride_a, stride_b,
                                stride_c);
        }
    };
    
    static std::unordered_map<uint64_t, evk::Pipeline> matmul_configs;
    
    static evk::Pipeline get_matmul_pipeline(MatMulConfig config) {
        assert(evk::GetFeatures().coopmat && "evk::ai::matmul requires evk::GetFeatures().coopmat");
        uint64_t key = config;
        auto it = matmul_configs.find(key);
        if (it != matmul_configs.end()) {
            return it->second;
        }
        evk::Pipeline pipeline = evk::CreatePipeline({
            .name = "matmul",
            .CS = detail::load_embedded_shader("matmul"),
            .constants = evk::Constant{
                uint32_t(config.m),
                uint32_t(config.k),
                uint32_t(config.n),
                uint32_t(config.tile_m),
                uint32_t(config.tile_n),
                uint32_t(config.acc_c),
                uint32_t(config.transpose_a),
                uint32_t(config.transpose_b),
                uint32_t(config.stride_a),
                uint32_t(config.stride_b),
                uint32_t(config.stride_c),
                uint32_t(config.fuse_residual),
                uint32_t(config.fuse_gelu),
            },
        });
        matmul_configs[key] = pipeline;
        return matmul_configs[key];
    }

    struct FlashConfig{
        uint32_t B;
        uint32_t H;
        uint32_t N;
        uint32_t D;
        float scale;

        operator uint64_t() const {
            return hash_combine(B, H, N, D, scale);
        }
    };
    static std::unordered_map<uint64_t, evk::Pipeline> flash_configs;
    static std::unordered_map<uint64_t, evk::Pipeline> causal_attention_configs;
    static std::unordered_map<uint64_t, evk::Pipeline> cached_attention_configs;
    static std::unordered_map<uint64_t, evk::Pipeline> tiled_attention_configs;

    static evk::Pipeline& get_matmul_32x64_pipeline(const MatMulConfig& config) {
        uint64_t key = hash_combine(uint64_t(config), 0x3264u);
        auto it = matmul_configs.find(key);
        if (it != matmul_configs.end()) return it->second;
        evk::Pipeline pipeline = evk::CreatePipeline({
            .name = "matmul_32x64",
            .CS = detail::load_embedded_shader("matmul_32x64"),
            .constants = evk::Constant{
                uint32_t(config.m),
                uint32_t(config.k),
                uint32_t(config.n),
                uint32_t(config.acc_c),
                uint32_t(config.transpose_a),
                uint32_t(config.transpose_b),
                uint32_t(config.stride_a),
                uint32_t(config.stride_b),
                uint32_t(config.stride_c),
                uint32_t(config.fuse_residual),
            },
        });
        matmul_configs[key] = pipeline;
        return matmul_configs[key];
    }

    static evk::Pipeline& get_matmul_32x32_pipeline(const MatMulConfig& config) {
        uint64_t key = hash_combine(uint64_t(config), 0x3232u);
        auto it = matmul_configs.find(key);
        if (it != matmul_configs.end()) return it->second;
        evk::Pipeline pipeline = evk::CreatePipeline({
            .name = "matmul_32x32",
            .CS = detail::load_embedded_shader("matmul_32x32"),
            .constants = evk::Constant{
                uint32_t(config.m),
                uint32_t(config.k),
                uint32_t(config.n),
                uint32_t(config.acc_c),
                uint32_t(config.transpose_a),
                uint32_t(config.transpose_b),
                uint32_t(config.stride_a),
                uint32_t(config.stride_b),
                uint32_t(config.stride_c),
                uint32_t(config.fuse_residual),
            },
        });
        matmul_configs[key] = pipeline;
        return matmul_configs[key];
    }

    static uint32_t causal_attention_tile_width(uint32_t d) {
        return d % 64u == 0u ? 64u : (d % 32u == 0u ? 32u : 16u);
    }

    static evk::Pipeline& causal_attention_pipeline(uint32_t n, uint32_t d, uint32_t stage,
                                                    uint32_t window) {
        auto& pipeline = causal_attention_configs[hash_combine(n, d, stage, window)];
        if (!pipeline) {
            const char* name = stage == 2u ? "causal_attention_bwd" : "causal_attention";
            uint32_t variant = stage == 2u ? causal_attention_tile_width(d) : uint32_t(stage == 1u);
            pipeline = evk::CreatePipeline({
                .name = name,
                .CS = detail::load_embedded_shader(name),
                .constants = evk::Constant{n, d, variant, window},
            });
        }
        return pipeline;
    }

    static evk::Pipeline& causal_attention_mha_pipeline(uint32_t n, uint32_t dh, uint32_t heads, uint32_t stage) {
        auto& pipeline = causal_attention_configs[hash_combine(n, dh, heads, 100u + stage)];
        if (!pipeline) {
            const char* name = stage == 2u ? "causal_attention_mha_bwd" : "causal_attention_mha";
            uint32_t variant = stage == 2u ? causal_attention_tile_width(dh) : uint32_t(stage == 1u);
            pipeline = evk::CreatePipeline({
                .name = name,
                .CS = detail::load_embedded_shader(name),
                .constants = evk::Constant{n, dh, heads, variant},
            });
        }
        return pipeline;
    }

    static void ensure_flash_scratch(uint32_t B, uint32_t H, uint32_t N, uint32_t Dh) {
        const uint64_t TILE_M = 16u;
        const uint64_t TILE_J = 16u;
        uint64_t tilesPerBH = (uint64_t(N) + TILE_M - 1u) / TILE_M;

        // flash_attention_bwd stores both a 16x16 probabilities tile and a 16xDh tile.
        // Reuse the same buffer for forward so both paths can run independently.
        uint64_t ptileElems = TILE_M * TILE_J;
        uint64_t otileElems = TILE_M * uint64_t(Dh);
        uint64_t perTileElems = ptileElems + otileElems;
        uint64_t totalElems = uint64_t(B) * uint64_t(H) * tilesPerBH * perTileElems;

        if (!pipelines->flash_scratch || pipelines->flash_scratch_elems < totalElems) {
            if (pipelines->flash_scratch) {
                pipelines->flash_scratch = {};
            }
            pipelines->flash_scratch = evk::CreateBuffer({
                .size = totalElems * sizeof(float16_t),
                .usage = evk::BufferUsage::Storage,
            });
            pipelines->flash_scratch_elems = totalElems;
        }
    }

    static evk::Pipeline get_flash_pipeline(const FlashConfig& config) {
        assert(evk::GetFeatures().coopmat && "evk::ai::flash_attention requires evk::GetFeatures().coopmat");
        uint64_t key = config;
        auto it = flash_configs.find(key);
        if (it != flash_configs.end()) {
            return it->second;
        }
        evk::Pipeline pipeline = evk::CreatePipeline({
            .name = "flash_attention",
            .CS = detail::load_embedded_shader("flash_attention"),
            .constants = evk::Constant{
                uint32_t(config.B),
                uint32_t(config.H),
                uint32_t(config.N),
                uint32_t(config.D),
                float(config.scale),
            },
        });
        flash_configs[key] = pipeline;
        return pipeline;
    }

    void AdamState::init(uint32_t num_elements) {
        uint32_t size = num_elements * sizeof(float16_t);
        m_buffer = evk::CreateBuffer({
            .size = size,
            .usage = evk::BufferUsage::Storage | evk::BufferUsage::TransferDst,
        });
        v_buffer = evk::CreateBuffer({
            .size = size,
            .usage = evk::BufferUsage::Storage | evk::BufferUsage::TransferDst,
        });
        // Zero-initialize moment buffers
        evk::Buffer zero_buf = evk::CreateBuffer({
            .size = size,
            .usage = evk::BufferUsage::TransferSrc,
            .memoryType = evk::MemoryType::CPU,
        });
        memset(zero_buf.GetPtr(), 0, size);
        auto& cmd = evk::ai::GetCmd();
        cmd.copy(zero_buf, m_buffer, size);
        cmd.copy(zero_buf, v_buffer, size);
        evk::ai::SubmitCmd(true);
        t = 0;
        // Seeds stochastic rounding. Creation order is deterministic; buffer addresses are not.
        static uint32_t next_id = 0;
        id = ++next_id;
    }

    void AdamState::reset() {
        m_buffer = {};
        v_buffer = {};
        t = 0;
    }

    void initialize() {
        pipelines = std::make_unique<Pipelines>();
        if (evk::GetFeatures().coopmat) {
            pipelines->flash_attn = create_named_compute_pipeline("flash_attention");
            pipelines->flash_attn_bwd = create_named_compute_pipeline("flash_attention_bwd");
        }
        pipelines->mse_loss = create_named_compute_pipeline("mse_loss");
        pipelines->ppo_loss = create_named_compute_pipeline("ppo_loss");
        pipelines->sgd = create_named_compute_pipeline("sgd");
        pipelines->adam = create_named_compute_pipeline("adam");
        pipelines->add = create_named_compute_pipeline("add");
        pipelines->softmax = create_named_compute_pipeline("softmax");
        pipelines->softmax_bwd = create_named_compute_pipeline("softmax_bwd");
        pipelines->cross_entropy = create_named_compute_pipeline("cross_entropy");
        pipelines->cross_entropy_count = create_named_compute_pipeline("cross_entropy_count");
        pipelines->cross_entropy_scale = create_named_compute_pipeline("cross_entropy_scale");
        pipelines->embed = create_named_compute_pipeline("embed");
        pipelines->embed_bwd = create_named_compute_pipeline("embed_bwd");
        pipelines->greedy_sample = create_named_compute_pipeline("greedy_sample");
        pipelines->swiglu = create_named_compute_pipeline("swiglu");
        pipelines->causal_depthwise_conv = create_named_compute_pipeline("causal_depthwise_conv");
        pipelines->attention_cache_append = create_named_compute_pipeline("attention_cache_append");
        pipelines->position_add = create_named_compute_pipeline("position_add");
        pipelines->position_add_bwd = create_named_compute_pipeline("position_add_bwd");
        pipelines->gated_delta_projected_step =
            create_named_compute_pipeline("gated_delta_projected_step");
        pipelines->gated_delta_prepare = create_named_compute_pipeline("gated_delta_prepare");
        pipelines->rope = create_named_compute_pipeline("rope");
        pipelines->rope_bwd = create_named_compute_pipeline("rope_bwd");
        pipelines->causal_mask = create_named_compute_pipeline("causal_mask");
        pipelines->relu = create_named_compute_pipeline("relu");
        pipelines->relu_bwd = create_named_compute_pipeline("relu_bwd");
        pipelines->conv2d = create_named_compute_pipeline("conv2d");
        pipelines->conv2d_3x3 = create_named_compute_pipeline("conv2d_3x3");
        pipelines->max_pool2d = create_named_compute_pipeline("max_pool2d");
        pipelines->upsample2d = create_named_compute_pipeline("upsample2d");
        pipelines->concat = create_named_compute_pipeline("concat");
        pipelines->nchw_to_rgb = create_named_compute_pipeline("nchw_to_rgb");
        pipelines->gelu = create_named_compute_pipeline("gelu");
        pipelines->gelu_bwd = create_named_compute_pipeline("gelu_bwd");
        pipelines->scale = create_named_compute_pipeline("scale");
        pipelines->zero = create_named_compute_pipeline("zero");
        pipelines->sum_batch = create_named_compute_pipeline("sum_batch");
        pipelines->rms_norm = create_named_compute_pipeline("rms_norm");
        pipelines->rms_norm_bwd = create_named_compute_pipeline("rms_norm_bwd");
        pipelines->matmul_weight_bwd =
            create_named_compute_pipeline("matmul_weight_bwd");
        pipelines->cross_entropy_accum = {};
        pipelines->cross_entropy_capacity = 0;
        pipelines->flash_scratch = {};
        pipelines->flash_scratch_elems = 0;
    }

    void shutdown() {
        pipelines.reset();
        matmul_configs.clear();
        flash_configs.clear();
        causal_attention_configs.clear();
        cached_attention_configs.clear();
        tiled_attention_configs.clear();
    }

    void matmul(Tensor& a, Tensor& b, Tensor& c, bool transpose_a, bool transpose_b,
                bool acc_c, uint8_t TILE_M, uint8_t TILE_N, Tensor* residual,
                Tensor* gelu_output, bool barrier) {
        const uint32_t TILE_K = 16u;

        // Basic rank and batch compatibility
        assert(a.shape.rank() >= 2);
        assert(b.shape.rank() >= 2);
        assert(c.shape.rank() >= 2);
        uint32_t batchA = (a.shape.rank() >= 3) ? a.shape.batch_size(2) : 1u;
        uint32_t batchB = (b.shape.rank() >= 3) ? b.shape.batch_size(2) : 1u;
        uint32_t batchC = (c.shape.rank() >= 3) ? c.shape.batch_size(2) : 1u;
        uint32_t batch = (std::max)({batchA, batchB, batchC});
        // Allow broadcasting for inputs; C must match final batch if batch>1
        assert(batchA == batch || batchA == 1u);
        assert(batchB == batch || batchB == 1u);
        assert(batchC == batch || (batch == 1u && batchC == 1u));

        // Logical matrix dimensions honoring transpose flags
        // A logical dims: (M x K) if !transpose_a, else (K x M)
        // B logical dims: (K x N) if !transpose_b, else (N x K)
        uint32_t a_rows = transpose_a ? a.shape[-1] : a.shape[-2];
        uint32_t a_cols = transpose_a ? a.shape[-2] : a.shape[-1];
        uint32_t b_rows = transpose_b ? b.shape[-1] : b.shape[-2];
        uint32_t b_cols = transpose_b ? b.shape[-2] : b.shape[-1];

        // Inner dimension must match
        assert(a_cols == b_rows);

        // Output C must be (M x N) where M=a_rows, N=b_cols
        assert(c.shape[-2] == a_rows);
        assert(c.shape[-1] == b_cols);

        // Tile compatibility with physical tensor strides: we operate on the logical dims
        uint32_t M = a_rows;
        uint32_t K = a_cols;
        uint32_t N = b_cols;

        // Optional tile divisibility assertions (match shader tile assumptions)
        assert(M % TILE_M == 0);
        assert(K % TILE_K == 0);
        assert(K % TILE_K == 0); // for B's K
        assert(N % TILE_N == 0);
        assert(c.shape[-2] % TILE_M == 0);
        assert(c.shape[-1] % TILE_N == 0);

        // Compute per-batch strides in elements and allow broadcast via zero stride for inputs
        uint32_t elemsA = a.shape[-2] * a.shape[-1];
        uint32_t elemsB = b.shape[-2] * b.shape[-1];
        uint32_t elemsC = c.shape[-2] * c.shape[-1];
        uint32_t strideA = (batchA == 1u && batch > 1u) ? 0u : elemsA;
        uint32_t strideB = (batchB == 1u && batch > 1u) ? 0u : elemsB;
        uint32_t strideC = elemsC; // output cannot be broadcast across batches

        auto& cmd = evk::ai::GetCmd();
        cmd.push(evk::Constant{
            a.buffer.GetReference(),
            b.buffer.GetReference(),
            c.buffer.GetReference(),
            (residual ? residual->buffer : c.buffer).GetReference(),
            (gelu_output ? gelu_output->buffer : c.buffer).GetReference(),
        });

        if (!gelu_output && (M % 32u) == 0u && (N % 64u) == 0u) {
            cmd.bind(get_matmul_32x64_pipeline(MatMulConfig{
                .m = uint16_t(M),
                .k = uint16_t(K),
                .n = uint16_t(N),
                .tile_m = 32u,
                .tile_n = 64u,
                .acc_c = acc_c,
                .transpose_a = transpose_a,
                .transpose_b = transpose_b,
                .fuse_residual = residual ? uint8_t(1u) : uint8_t(0u),
                .fuse_gelu = 0u,
                .stride_a = strideA,
                .stride_b = strideB,
                .stride_c = strideC,
            }));
            cmd.dispatch(N / 64u, M / 32u, batch);
            if (barrier) cmd.computeBarrier();
            return;
        }
        if (!gelu_output && (M % 32u) == 0u && (N % 32u) == 0u) {
            cmd.bind(get_matmul_32x32_pipeline(MatMulConfig{
                .m = uint16_t(M),
                .k = uint16_t(K),
                .n = uint16_t(N),
                .tile_m = 32u,
                .tile_n = 32u,
                .acc_c = acc_c,
                .transpose_a = transpose_a,
                .transpose_b = transpose_b,
                .fuse_residual = residual ? uint8_t(1u) : uint8_t(0u),
                .fuse_gelu = 0u,
                .stride_a = strideA,
                .stride_b = strideB,
                .stride_c = strideC,
            }));
            cmd.dispatch(N / 32u, M / 32u, batch);
            if (barrier) cmd.computeBarrier();
            return;
        }
        uint32_t tilesCols = N / TILE_N; // columns
        uint32_t tilesRows = M / TILE_M; // rows
        cmd.bind(get_matmul_pipeline(MatMulConfig{
            .m = uint16_t(M),
            .k = uint16_t(K),
            .n = uint16_t(N),
            .tile_m = TILE_M,
            .tile_n = TILE_N,
            .acc_c = acc_c,
            .transpose_a = transpose_a,
            .transpose_b = transpose_b,
            .fuse_residual = residual ? uint8_t(1u) : uint8_t(0u),
            .fuse_gelu = gelu_output ? uint8_t(1u) : uint8_t(0u),
            .stride_a = strideA,
            .stride_b = strideB,
            .stride_c = strideC,
        }));
        cmd.dispatch(tilesCols, tilesRows, batch);
        if (barrier) cmd.computeBarrier();
    }

    void matmul_weight_backward(Tensor& input, Tensor& grad_output,
                                Tensor& grad_weight, bool barrier) {
        assert(input.shape.rank() == 3u && grad_output.shape.rank() == 3u);
        uint32_t batch_size = input.shape[0];
        uint32_t row_count = input.shape[1];
        uint32_t input_dim = input.shape[2];
        uint32_t output_dim = grad_output.shape[2];
        assert(grad_output.shape[0] == batch_size &&
               grad_output.shape[1] == row_count);
        assert(grad_weight.shape == Shape({input_dim, output_dim}));
        assert((row_count % 16u) == 0u && (input_dim % 16u) == 0u &&
               (output_dim % 16u) == 0u);
        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->matmul_weight_bwd);
        cmd.push(evk::Constant{
            input.buffer.GetReference(), grad_output.buffer.GetReference(),
            grad_weight.buffer.GetReference(), batch_size, row_count,
            input_dim, output_dim,
        });
        cmd.dispatch(output_dim / 16u, input_dim / 16u, 1u);
        if (barrier) cmd.computeBarrier();
    }

    void causal_attention(Tensor& q, Tensor& k, Tensor& v, Tensor& probabilities,
                          Tensor& output, float scale, uint32_t window) {
        assert(q.shape.rank() == 3u && q.shape == k.shape &&
               q.shape == v.shape && q.shape == output.shape);
        uint32_t b = q.shape[0], n = q.shape[1], d = q.shape[2];
        assert(supports_fused_causal_attention(n, d));
        assert(probabilities.shape == Shape({b, n, n}));
        auto& cmd = GetCmd();
        cmd.bind(causal_attention_pipeline(n, d, 0u, window));
        cmd.push(evk::Constant{
            q.buffer.GetReference(), k.buffer.GetReference(), v.buffer.GetReference(),
            probabilities.buffer.GetReference(), output.buffer.GetReference(), scale,
        });
        cmd.dispatch(1u, n / 16u, b);
        cmd.computeBarrier();
    }

    void causal_attention_backward(Tensor& q, Tensor& k, Tensor& v, Tensor& probabilities,
                                   Tensor& grad_output, Tensor& grad_q, Tensor& grad_k,
                                   Tensor& grad_v, Tensor& grad_scores, float scale, uint32_t window) {
        assert(q.shape.rank() == 3u && q.shape == k.shape && q.shape == v.shape);
        assert(q.shape == grad_output.shape && q.shape == grad_q.shape &&
               q.shape == grad_k.shape && q.shape == grad_v.shape);
        uint32_t b = q.shape[0], n = q.shape[1], d = q.shape[2];
        assert(supports_fused_causal_attention(n, d));
        assert(probabilities.shape == Shape({b, n, n}) &&
               probabilities.shape == grad_scores.shape);
        auto& cmd = GetCmd();
        cmd.bind(causal_attention_pipeline(n, d, 1u, window));
        cmd.push(evk::Constant{
            grad_output.buffer.GetReference(), v.buffer.GetReference(), v.buffer.GetReference(),
            probabilities.buffer.GetReference(), grad_scores.buffer.GetReference(), scale,
        });
        cmd.dispatch(1u, n / 16u, b);
        cmd.computeBarrier();
        // Independent workgroups cannot accumulate into aliased gradient buffers.
        if (grad_q.buffer.GetReference() == grad_k.buffer.GetReference() ||
            grad_q.buffer.GetReference() == grad_v.buffer.GetReference() ||
            grad_k.buffer.GetReference() == grad_v.buffer.GetReference()) {
            matmul(probabilities, grad_output, grad_v, true, false, true, 16, 16);
            matmul(grad_scores, k, grad_q, false, false, true, 16, 16);
            matmul(grad_scores, q, grad_k, true, false, true, 16, 16);
            return;
        }
        cmd.bind(causal_attention_pipeline(n, d, 2u, window));
        cmd.push(evk::Constant{
            q.buffer.GetReference(), k.buffer.GetReference(), probabilities.buffer.GetReference(),
            grad_output.buffer.GetReference(), grad_scores.buffer.GetReference(),
            grad_q.buffer.GetReference(), grad_k.buffer.GetReference(), grad_v.buffer.GetReference(),
        });
        cmd.dispatch(d / causal_attention_tile_width(d), n / 16u, b * 3u);
        cmd.computeBarrier();
    }

    void causal_attention_mha(Tensor& qkv, Tensor& probabilities, Tensor& output,
                              uint32_t heads, float scale) {
        assert(qkv.shape.rank() == 3u && output.shape.rank() == 3u);
        uint32_t b = output.shape[0], n = output.shape[1], d = output.shape[2];
        assert(qkv.shape == Shape({b, n, 3u * d}));
        assert(heads > 0u && (d % heads) == 0u);
        uint32_t dh = d / heads;
        assert(supports_fused_causal_attention(n, dh));
        assert(probabilities.shape == Shape({b * heads, n, n}));
        auto& cmd = GetCmd();
        cmd.bind(causal_attention_mha_pipeline(n, dh, heads, 0u));
        cmd.push(evk::Constant{
            qkv.buffer.GetReference(), output.buffer.GetReference(),
            probabilities.buffer.GetReference(), output.buffer.GetReference(), scale,
        });
        cmd.dispatch(1u, n / 16u, b * heads);
        cmd.computeBarrier();
    }

    void causal_attention_mha_backward(Tensor& qkv, Tensor& probabilities, Tensor& grad_output,
                                       Tensor& grad_qkv, Tensor& grad_scores,
                                       uint32_t heads, float scale) {
        assert(qkv.shape.rank() == 3u && grad_output.shape.rank() == 3u && grad_qkv.shape == qkv.shape);
        uint32_t b = grad_output.shape[0], n = grad_output.shape[1], d = grad_output.shape[2];
        assert(qkv.shape == Shape({b, n, 3u * d}));
        assert(heads > 0u && (d % heads) == 0u);
        uint32_t dh = d / heads;
        assert(supports_fused_causal_attention(n, dh));
        assert(probabilities.shape == Shape({b * heads, n, n}) && grad_scores.shape == probabilities.shape);
        auto& cmd = GetCmd();
        cmd.bind(causal_attention_mha_pipeline(n, dh, heads, 1u));
        cmd.push(evk::Constant{
            qkv.buffer.GetReference(), grad_output.buffer.GetReference(),
            probabilities.buffer.GetReference(), grad_scores.buffer.GetReference(), scale,
        });
        cmd.dispatch(1u, n / 16u, b * heads);
        cmd.computeBarrier();
        uint32_t total_z = b * heads * 3u;
        cmd.bind(causal_attention_mha_pipeline(n, dh, heads, 2u));
        cmd.push(evk::Constant{
            qkv.buffer.GetReference(), probabilities.buffer.GetReference(),
            grad_output.buffer.GetReference(), grad_scores.buffer.GetReference(),
            grad_qkv.buffer.GetReference(), total_z,
        });
        cmd.dispatch(dh / causal_attention_tile_width(dh), n / 16u, (total_z + 3u) / 4u);
        cmd.computeBarrier();
    }

    static void dispatch_tiled_attention(Tensor& q, Tensor& k, Tensor& v, Tensor& stats,
        Tensor& output, Tensor& dy, Tensor& dq, Tensor& dk, Tensor& dv,
        float scale, uint32_t window, uint32_t stage) {
        assert(q.shape.rank() == 3u && q.shape == k.shape && q.shape == v.shape);
        uint32_t b = q.shape[0], n = q.shape[1], d = q.shape[2];
        uint32_t splits = tiled_attention_splits(b, n, d);
        assert(stats.shape == Shape({b, n, 9u + (splits > 1u ? 3u * splits * d : 0u)}));
        bool cooperative = (stage == 0u || stage >= 4u) && n % 16u == 0u && d % 16u == 0u && evk::GetFeatures().coopmat;
        const char* shader = cooperative ? (stage == 0u ? "causal_attention_tiled_fwd" : "causal_attention_tiled_bwd") : "causal_attention_tiled";
        uint32_t wide_accumulation = n > 128u ? 1u : 0u;
        uint32_t partitions = cooperative && stage >= 5u ? splits : 1u;
        uint32_t aliased = stage == 7u && (dq.buffer.GetReference() == dk.buffer.GetReference() ||
            dq.buffer.GetReference() == dv.buffer.GetReference() || dk.buffer.GetReference() == dv.buffer.GetReference());
        auto& pipeline = tiled_attention_configs[hash_combine(d, stage, cooperative, wide_accumulation, partitions, aliased)];
        if (!pipeline) pipeline = evk::CreatePipeline({
            .name = shader, .CS = detail::load_embedded_shader(shader),
            .constants = evk::Constant{d, stage, wide_accumulation, partitions, aliased},
        });
        auto& cmd = GetCmd();
        cmd.bind(pipeline);
        cmd.push(evk::Constant{q.buffer.GetReference(), k.buffer.GetReference(), v.buffer.GetReference(),
            output.buffer.GetReference(), stats.buffer.GetReference(), dy.buffer.GetReference(),
            dq.buffer.GetReference(), dk.buffer.GetReference(), dv.buffer.GetReference(), n, window, scale});
        cmd.dispatch(cooperative ? n / 16u : (std::min)(n, 65535u), b,
            cooperative ? (stage == 7u ? 1u : partitions * (stage == 8u ? 2u : 1u)) : (n + 65534u) / 65535u);
        cmd.computeBarrier();
    }

    void causal_attention_tiled(Tensor& q, Tensor& k, Tensor& v, Tensor& stats,
                                Tensor& output, float scale, uint32_t window) {
        assert(output.shape == q.shape);
        dispatch_tiled_attention(q, k, v, stats, output, output, output, output, output, scale, window, 0u);
    }

    void causal_attention_tiled_backward(Tensor& q, Tensor& k, Tensor& v, Tensor& output, Tensor& stats,
        Tensor& grad_output, Tensor& grad_q, Tensor& grad_k, Tensor& grad_v, float scale, uint32_t window) {
        assert(output.shape == q.shape);
        assert(q.shape == grad_output.shape && q.shape == grad_q.shape && q.shape == grad_k.shape && q.shape == grad_v.shape);
        bool cooperative = q.shape[1] % 16u == 0u && q.shape[2] % 16u == 0u && evk::GetFeatures().coopmat;
        uint32_t last_stage = cooperative && tiled_attention_splits(q.shape[0], q.shape[1], q.shape[2]) > 1u ?
            7u : (cooperative ? 6u : 2u);
        if (last_stage == 7u)
            dispatch_tiled_attention(q, k, v, stats, output, grad_output, grad_q, grad_k, grad_v, scale, window, 8u);
        for (uint32_t stage = last_stage == 7u ? 7u : (cooperative ? 4u : 1u); stage <= last_stage; ++stage)
            dispatch_tiled_attention(q, k, v, stats, output, grad_output, grad_q, grad_k, grad_v, scale, window, stage);
    }

    void attention_cache_append(Tensor& k, Tensor& v, Tensor& key_cache, Tensor& value_cache,
                                uint32_t position, float rope_base) {
        assert(k.shape == v.shape && key_cache.shape == value_cache.shape);
        assert(k.shape.rank() == 3u && k.shape[0] == 1u && key_cache.shape.rank() == 3u);
        uint32_t b = key_cache.shape[0], c = key_cache.shape[1], d = key_cache.shape[2];
        assert(c > 0u && d % 2u == 0u && k.shape[1] >= b && k.shape[2] == d);
        auto& cmd = GetCmd();
        cmd.bind(pipelines->attention_cache_append);
        cmd.push(evk::Constant{k.buffer.GetReference(), v.buffer.GetReference(),
            key_cache.buffer.GetReference(), value_cache.buffer.GetReference(),
            b, c, d, position, rope_base});
        cmd.dispatch((b * d / 2u + 255u) / 256u, 1u, 1u);
        cmd.computeBarrier();
    }

    void cached_attention(Tensor& q, Tensor& key_cache, Tensor& value_cache,
                          Tensor& output, uint32_t position) {
        assert(q.shape == output.shape && key_cache.shape == value_cache.shape);
        assert(q.shape.rank() == 3u && q.shape[0] == 1u && key_cache.shape.rank() == 3u);
        uint32_t b = key_cache.shape[0], c = key_cache.shape[1], d = key_cache.shape[2];
        assert(c > 0u && d > 0u && q.shape[1] == b && q.shape[2] == d);
        auto& pipeline = cached_attention_configs[hash_combine(c, d)];
        const char* shader = c <= 256u ? "cached_attention" : "cached_attention_tiled";
        if (!pipeline) pipeline = evk::CreatePipeline({
            .name = shader, .CS = detail::load_embedded_shader(shader),
            .constants = evk::Constant{c, d},
        });
        auto& cmd = GetCmd();
        cmd.bind(pipeline);
        cmd.push(evk::Constant{q.buffer.GetReference(), key_cache.buffer.GetReference(),
            value_cache.buffer.GetReference(), output.buffer.GetReference(), position});
        cmd.dispatch(b, 1u, 1u);
        cmd.computeBarrier();
    }

    static void dispatch_depthwise_conv(Tensor& input, Tensor& weight, Tensor& gradient,
        Tensor& output, Tensor& state, uint32_t batches, uint32_t length,
        uint32_t mode, uint32_t position = 0) {
        assert(weight.shape.rank() == 2u && weight.shape[0] > 0u);
        uint32_t channels = weight.shape[1], kernel = weight.shape[0];
        uint32_t count = mode == 2u ? kernel * channels : batches * length * channels;
        auto& cmd = GetCmd();
        cmd.bind(pipelines->causal_depthwise_conv);
        cmd.push(evk::Constant{input.buffer.GetReference(), weight.buffer.GetReference(),
            gradient.buffer.GetReference(), output.buffer.GetReference(), state.buffer.GetReference(),
            batches, length, channels, kernel, mode, position});
        cmd.dispatch((count + 255u) / 256u, 1u, 1u);
        cmd.computeBarrier();
    }

    void causal_depthwise_conv(Tensor& input, Tensor& weight, Tensor& output) {
        assert(input.shape.rank() == 3u && input.shape == output.shape && input.shape[2] == weight.shape[1]);
        dispatch_depthwise_conv(input, weight, input, output, input, input.shape[0], input.shape[1], 0u);
    }

    void causal_depthwise_conv_backward(Tensor& input, Tensor& weight, Tensor& grad_output,
                                        Tensor& grad_input, Tensor& grad_weight) {
        assert(input.shape.rank() == 3u && input.shape == grad_output.shape && input.shape == grad_input.shape);
        assert(weight.shape == grad_weight.shape && input.shape[2] == weight.shape[1]);
        dispatch_depthwise_conv(input, weight, grad_output, grad_input, input, input.shape[0], input.shape[1], 1u);
        dispatch_depthwise_conv(input, weight, grad_output, grad_weight, input, input.shape[0], input.shape[1], 2u);
    }

    void causal_depthwise_conv_step(Tensor& input, Tensor& weight, Tensor& state,
                                    Tensor& output, uint32_t position) {
        assert(input.shape.rank() == 3u && input.shape[0] == 1u && input.shape == output.shape);
        assert(state.shape == Shape({input.shape[1], weight.shape[0], input.shape[2]}));
        assert(input.shape[2] == weight.shape[1]);
        dispatch_depthwise_conv(input, weight, input, output, state, input.shape[1], 1u, 3u, position);
    }

    void swiglu(Tensor& input, Tensor& output) {
        assert(input.shape.count() == 2u * output.shape.count());
        assert(input.shape[-1] == 2u * output.shape[-1]);
        auto& cmd = GetCmd();
        cmd.bind(pipelines->swiglu);
        cmd.push(evk::Constant{input.buffer.GetReference(), output.buffer.GetReference(),
            input.buffer.GetReference(), output.shape[-1], output.shape.count(), 0u});
        cmd.dispatch((output.shape.count() + 255u) / 256u, 1u, 1u);
        cmd.computeBarrier();
    }

    void swiglu_backward(Tensor& input, Tensor& grad_output, Tensor& grad_input, bool overwrite) {
        assert(input.shape == grad_input.shape && input.shape.count() == 2u * grad_output.shape.count());
        auto& cmd = GetCmd();
        cmd.bind(pipelines->swiglu);
        cmd.push(evk::Constant{input.buffer.GetReference(), grad_output.buffer.GetReference(),
            grad_input.buffer.GetReference(), grad_output.shape[-1], grad_output.shape.count(), overwrite ? 2u : 1u});
        cmd.dispatch((grad_output.shape.count() + 255u) / 256u, 1u, 1u);
        cmd.computeBarrier();
    }

    void flash_attention(Tensor& q, Tensor& k, Tensor& v, Tensor& o) {
        assert(q.shape.rank() == 3);
        assert(k.shape.rank() == 3);
        assert(v.shape.rank() == 3);
        assert(o.shape.rank() == 3);

        uint32_t B = q.shape[0];
        uint32_t N = q.shape[1];
        uint32_t D = q.shape[2]; // total model dim
        assert(k.shape[0] == B && k.shape[1] == N);
        assert(v.shape[0] == B && v.shape[1] == N);
        assert(o.shape[0] == B && o.shape[1] == N && o.shape[2] == D);

        uint32_t Dh = k.shape[2];
        assert(v.shape[2] == Dh);
        assert(D % Dh == 0);
        uint32_t H = D / Dh;

        float scale = 1.0f / std::sqrt(float(Dh));
        ensure_flash_scratch(B, H, N, Dh);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(get_flash_pipeline(FlashConfig{B, H, N, D, scale}));
        cmd.push(evk::Constant{
            q.buffer.GetReference(),
            k.buffer.GetReference(),
            v.buffer.GetReference(),
            o.buffer.GetReference(),
            pipelines->flash_scratch.GetReference(),
        });

        // Dispatch over (tileRows, B*H)
        uint32_t groupX = 1u;
        uint32_t groupY = (N + 16u - 1u) / 16u;
        uint32_t groupZ = B * H;
        cmd.dispatch(groupX, groupY, groupZ);
        cmd.barrier();
    }

    void flash_attention_bwd(Tensor& q, Tensor& k, Tensor& v, Tensor& o, Tensor& dO, Tensor& dQ, Tensor& dK, Tensor& dV, uint32_t heads) {
        assert(q.shape.rank() == 3);
        assert(k.shape.rank() == 3);
        assert(v.shape.rank() == 3);
        assert(o.shape.rank() == 3);
        assert(dO.shape.rank() == 3);
        assert(dQ.shape.rank() == 3);
        assert(dK.shape.rank() == 3);
        assert(dV.shape.rank() == 3);

        uint32_t B = q.shape[0];
        uint32_t N = q.shape[1];
        uint32_t D = q.shape[2];
        uint32_t Dh = k.shape[2];
        assert(k.shape[0] == B && k.shape[1] == N && v.shape[0] == B && v.shape[1] == N);
        assert(o.shape[0] == B && o.shape[1] == N && o.shape[2] == D);
        assert(dO.shape[0] == B && dO.shape[1] == N && dO.shape[2] == D);
        assert(dQ.shape[0] == B && dQ.shape[1] == N && dQ.shape[2] == D);
        assert(dK.shape[0] == B && dK.shape[1] == N && dK.shape[2] == Dh);
        assert(dV.shape[0] == B && dV.shape[1] == N && dV.shape[2] == Dh);
        assert(D % Dh == 0);
        uint32_t H = D / Dh;
        if (heads != 0) {
            assert(heads == H);
        }

        float scale = 1.0f / std::sqrt(float(Dh));
        ensure_flash_scratch(B, H, N, Dh);

        // Zero-out dQ, dK, dV before writing (since shader writes absolute values, this is optional,
        // but we keep it to avoid stale data if shapes shrink across runs)
        {
            float16_t* z;
            z = dQ.cpu(); memset(z, 0, sizeof(float16_t) * dQ.shape.count()); dQ.cpu_upload();
            z = dK.cpu(); memset(z, 0, sizeof(float16_t) * dK.shape.count()); dK.cpu_upload();
            z = dV.cpu(); memset(z, 0, sizeof(float16_t) * dV.shape.count()); dV.cpu_upload();
        }

        // Pass 1: compute dQ (mode = 0). Grid over (iTiles=N/16, B*H)
        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->flash_attn_bwd);
        struct FlashBwdPush {
            uint64_t qBuf;
            uint64_t kBuf;
            uint64_t vBuf;
            uint64_t oBuf;
            uint64_t dOBuf;
            uint64_t dQBuf;
            uint64_t dKBuf;
            uint64_t dVBuf;
            uint64_t scratchBuf;
            uint32_t B;
            uint32_t H;
            uint32_t N;
            uint32_t D;
            float scale;
            uint32_t mode;
        } push0 = {
            q.buffer.GetReference(),
            k.buffer.GetReference(),
            v.buffer.GetReference(),
            o.buffer.GetReference(),
            dO.buffer.GetReference(),
            dQ.buffer.GetReference(),
            dK.buffer.GetReference(),
            dV.buffer.GetReference(),
            pipelines->flash_scratch.GetReference(),
            B, H, N, D,
            scale,
            0u,
        };
        cmd.push(push0);
        {
            const uint32_t TILE_M = 16u;
            uint32_t tilesI = (N + TILE_M - 1u) / TILE_M;
            cmd.dispatch(1u, tilesI, B * H);
        }
        cmd.barrier();

        // Pass 2: compute dK and dV (mode = 1). Grid over (jTiles=N/16, B)
        cmd.bind(pipelines->flash_attn_bwd);
        FlashBwdPush push1 = {
            q.buffer.GetReference(),
            k.buffer.GetReference(),
            v.buffer.GetReference(),
            o.buffer.GetReference(),
            dO.buffer.GetReference(),
            dQ.buffer.GetReference(),
            dK.buffer.GetReference(),
            dV.buffer.GetReference(),
            pipelines->flash_scratch.GetReference(),
            B, H, N, D,
            scale,
            1u,
        };
        cmd.push(push1);
        {
            const uint32_t TILE_J = 16u;
            uint32_t tilesJ = (N + TILE_J - 1u) / TILE_J;
            cmd.dispatch(1u, tilesJ, B);
        }
        cmd.barrier();
    }

    void mse_loss(Tensor& predicted, Tensor& target, Tensor& predGrad, Tensor& result) {
        assert(predicted.shape.rank() == target.shape.rank());
        assert(result.shape.rank() == 1);
        for (uint32_t i = 0; i < predicted.shape.rank(); ++i) {
            assert(predicted.shape[i] == target.shape[i]);
        }

        uint32_t totalElements = predicted.shape.count();

        // First pass: compute partial sums with GPU shader
        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->mse_loss);
        cmd.push(evk::Constant{
            predicted.buffer.GetReference(),
            target.buffer.GetReference(),
            result.buffer.GetReference(),
            predGrad.buffer.GetReference(),
            totalElements,
        });

        cmd.dispatch(1, 1, 1);
        cmd.barrier();
    }

    void ppo_loss(Tensor& head, Tensor& samples, uint32_t sample_offset, Tensor& head_grad,
                  uint32_t actions, float clip, float entropy_coef, float value_coef, float grad_scale) {
        assert(head.shape.count() == head_grad.shape.count());
        uint32_t width = head.shape[-1];
        uint32_t rows = uint32_t(head.shape.count() / width);
        assert(actions >= 1 && actions <= 16 && actions < width);
        assert(samples.shape[-1] == 4);
        assert((uint64_t(sample_offset) + rows) * 4u <= samples.shape.count());

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->ppo_loss);
        // One plain struct: an initializer list this long nests too deeply for MSVC.
        using Reference = decltype(head.buffer.GetReference());
        struct Push {
            Reference head, samples, grad;
            uint32_t rows, width, actions, sample_offset;
            float clip, entropy_coef, value_coef, grad_scale;
        };
        cmd.push(evk::Constant{Push{
            head.buffer.GetReference(), samples.buffer.GetReference(), head_grad.buffer.GetReference(),
            rows, width, actions, sample_offset,
            clip, entropy_coef, value_coef, grad_scale,
        }});

        const uint32_t WORKGROUP_SIZE = 64u;
        cmd.dispatch((rows + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE, 1, 1);
        cmd.barrier();
    }

    void sgd(Tensor& param, Tensor& gradient, float learning_rate) {
        assert(param.shape.rank() == gradient.shape.rank());
        for (uint32_t i = 0; i < param.shape.rank(); ++i) {
            assert(param.shape[i] == gradient.shape[i]);
        }

        uint32_t totalElements = param.shape.count();

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->sgd);
        cmd.push(evk::Constant{
            param.buffer.GetReference(),
            gradient.buffer.GetReference(),
            learning_rate,
            totalElements,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
    }

    void adam(Tensor& param, Tensor& gradient, AdamState& state,
              float learning_rate,
              float beta1,
              float beta2,
              float epsilon,
              bool stochastic_rounding) {
        assert(param.shape.rank() == gradient.shape.rank());
        for (uint32_t i = 0; i < param.shape.rank(); ++i) {
            assert(param.shape[i] == gradient.shape[i]);
        }

        uint32_t totalElements = param.shape.count();

        // Initialize state if needed
        if (!state.m_buffer) {
            state.init(totalElements);
        }

        // Increment timestep
        state.t++;

        // Compute bias correction terms
        float beta1_t = std::pow(beta1, float(state.t));
        float beta2_t = std::pow(beta2, float(state.t));
        float beta1CorrectionInv = 1.0f / (1.0f - beta1_t);
        float beta2CorrectionInv = 1.0f / (1.0f - beta2_t);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->adam);
        cmd.push(evk::Constant{
            param.buffer.GetReference(),
            gradient.buffer.GetReference(),
            state.m_buffer.GetReference(),
            state.v_buffer.GetReference(),
            learning_rate,
            beta1,
            beta2,
            beta1CorrectionInv,
            beta2CorrectionInv,
            epsilon,
            totalElements,
            // Distinct per optimizer state and step; never 0 when enabled.
            stochastic_rounding ? (uint32_t(state.t) * 2654435761u + state.id * 0x9E3779B9u) | 1u : 0u,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
    }

    void add(Tensor& a, Tensor& b, Tensor& c, bool barrier) {
        assert(a.shape.rank() == b.shape.rank());
        assert(a.shape.rank() == c.shape.rank());
        for (uint32_t i = 0; i < a.shape.rank(); ++i) {
            assert(a.shape[i] == b.shape[i]);
            assert(a.shape[i] == c.shape[i]);
        }

        uint32_t totalElements = a.shape.count();

        // Use GPU shader pipeline to perform elementwise add
        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->add);
        cmd.push(evk::Constant{
            a.buffer.GetReference(),
            b.buffer.GetReference(),
            c.buffer.GetReference(),
            totalElements,
        });
        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        if (barrier) cmd.computeBarrier();
    }

    void softmax(Tensor& in, Tensor& out, float input_scale, bool barrier) {
        assert(in.shape.rank() == out.shape.rank());
        for (uint32_t i = 0; i < in.shape.rank(); ++i) {
            assert(in.shape[i] == out.shape[i]);
        }

        uint32_t lastDim = in.shape[-1];
        uint32_t outerCount = in.shape.count() / lastDim;

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->softmax);
        cmd.push(evk::Constant{
            in.buffer.GetReference(),
            out.buffer.GetReference(),
            input_scale,
            lastDim,
            outerCount,
        });
        cmd.dispatch((outerCount + 3u) / 4u, 1, 1);
        if (barrier) cmd.computeBarrier();
    }

    void softmax_backward(Tensor& probs, Tensor& grad_out, Tensor& grad_in, float scale_factor, bool barrier) {
        assert(probs.shape.rank() == grad_out.shape.rank());
        assert(grad_in.shape.rank() == grad_out.shape.rank());

        uint32_t lastDim = probs.shape[-1];
        uint32_t outerCount = probs.shape.count() / lastDim;

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->softmax_bwd);
        cmd.push(evk::Constant{
            probs.buffer.GetReference(),
            grad_out.buffer.GetReference(),
            grad_in.buffer.GetReference(),
            scale_factor,
            lastDim,
            outerCount,
        });
        cmd.dispatch((outerCount + 3u) / 4u, 1, 1);
        if (barrier) cmd.computeBarrier();
    }

    void relu(Tensor& in, Tensor& out) {
        assert(in.shape.rank() == out.shape.rank());
        for (uint32_t i = 0; i < in.shape.rank(); ++i) {
            assert(in.shape[i] == out.shape[i]);
        }

        uint32_t totalElements = in.shape.count();

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->relu);
        cmd.push(evk::Constant{
            in.buffer.GetReference(),
            out.buffer.GetReference(),
            totalElements,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    void relu_backward(Tensor& grad_out, Tensor& in, Tensor& grad_in, bool accumulate) {
        assert(grad_out.shape.rank() == in.shape.rank());
        assert(grad_in.shape.rank() == in.shape.rank());

        uint32_t totalElements = in.shape.count();

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->relu_bwd);
        cmd.push(evk::Constant{
            grad_out.buffer.GetReference(),
            in.buffer.GetReference(),
            grad_in.buffer.GetReference(),
            totalElements,
            accumulate ? 1u : 0u,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    void conv2d(Tensor& input, Tensor& weight, Tensor& bias, Tensor& output,
                uint32_t stride, uint32_t padding) {
        assert(input.shape.rank() == 4);
        assert(weight.shape.rank() == 4);
        assert(bias.shape.rank() == 1);
        assert(output.shape.rank() == 4);
        assert(stride > 0);

        uint32_t batches = input.shape[0];
        uint32_t input_channels = input.shape[1];
        uint32_t input_height = input.shape[2];
        uint32_t input_width = input.shape[3];
        uint32_t output_channels = weight.shape[0];
        uint32_t kernel_height = weight.shape[2];
        uint32_t kernel_width = weight.shape[3];
        uint32_t output_height =
            (input_height + 2u * padding - kernel_height) / stride + 1u;
        uint32_t output_width =
            (input_width + 2u * padding - kernel_width) / stride + 1u;

        assert(weight.shape[1] == input_channels);
        assert(bias.shape[0] == output_channels);
        assert(output.shape[0] == batches && output.shape[1] == output_channels);
        assert(output.shape[2] == output_height && output.shape[3] == output_width);

        auto& cmd = GetCmd();
        bool use_3x3_fast_path = kernel_height == 3u && kernel_width == 3u && stride == 1u;
        cmd.bind(use_3x3_fast_path ? pipelines->conv2d_3x3 : pipelines->conv2d);
        struct PushConstants {
            uint64_t input;
            uint64_t weight;
            uint64_t bias;
            uint64_t output;
            uint32_t batches;
            uint32_t input_channels;
            uint32_t input_height;
            uint32_t input_width;
            uint32_t output_channels;
            uint32_t output_height;
            uint32_t output_width;
            uint32_t kernel_height;
            uint32_t kernel_width;
            uint32_t stride;
            uint32_t padding;
        } constants{
            input.buffer.GetReference(), weight.buffer.GetReference(),
            bias.buffer.GetReference(), output.buffer.GetReference(),
            batches, input_channels, input_height, input_width,
            output_channels, output_height, output_width,
            kernel_height, kernel_width, stride, padding,
        };
        cmd.push(&constants, sizeof(constants));
        uint32_t output_planes = use_3x3_fast_path
            ? batches * ((output_channels + 7u) / 8u)
            : batches * output_channels;
        uint32_t spatial_tile_width = use_3x3_fast_path ? 16u : 8u;
        cmd.dispatch((output_width + spatial_tile_width - 1u) / spatial_tile_width,
                     (output_height + 7u) / 8u,
                     output_planes);
        cmd.barrier();
    }

    void max_pool2d(Tensor& input, Tensor& output,
                    uint32_t kernel_size, uint32_t stride) {
        assert(input.shape.rank() == 4 && output.shape.rank() == 4);
        assert(kernel_size > 0 && stride > 0);

        uint32_t batches = input.shape[0];
        uint32_t channels = input.shape[1];
        uint32_t input_height = input.shape[2];
        uint32_t input_width = input.shape[3];
        uint32_t output_height = (input_height - kernel_size) / stride + 1u;
        uint32_t output_width = (input_width - kernel_size) / stride + 1u;
        assert(output.shape[0] == batches && output.shape[1] == channels);
        assert(output.shape[2] == output_height && output.shape[3] == output_width);

        auto& cmd = GetCmd();
        cmd.bind(pipelines->max_pool2d);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            output.buffer.GetReference(),
            batches,
            channels,
            input_height,
            input_width,
            output_height,
            output_width,
            kernel_size,
            stride,
        });
        cmd.dispatch((output_width + 7u) / 8u,
                     (output_height + 7u) / 8u,
                     batches * channels);
        cmd.barrier();
    }

    void upsample2d(Tensor& input, Tensor& output, uint32_t scale) {
        assert(input.shape.rank() == 4 && output.shape.rank() == 4);
        assert(scale > 0);

        uint32_t batches = input.shape[0];
        uint32_t channels = input.shape[1];
        uint32_t input_height = input.shape[2];
        uint32_t input_width = input.shape[3];
        uint32_t output_height = input_height * scale;
        uint32_t output_width = input_width * scale;
        assert(output.shape[0] == batches && output.shape[1] == channels);
        assert(output.shape[2] == output_height && output.shape[3] == output_width);

        auto& cmd = GetCmd();
        cmd.bind(pipelines->upsample2d);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            output.buffer.GetReference(),
            batches,
            channels,
            input_height,
            input_width,
            scale,
        });
        cmd.dispatch((output_width + 7u) / 8u,
                     (output_height + 7u) / 8u,
                     batches * channels);
        cmd.barrier();
    }

    void concat_channels(Tensor& a, Tensor& b, Tensor& output) {
        assert(a.shape.rank() == 4 && b.shape.rank() == 4 && output.shape.rank() == 4);
        assert(a.shape[0] == b.shape[0]);
        assert(a.shape[2] == b.shape[2] && a.shape[3] == b.shape[3]);

        uint32_t batches = a.shape[0];
        uint32_t channels_a = a.shape[1];
        uint32_t channels_b = b.shape[1];
        uint32_t height = a.shape[2];
        uint32_t width = a.shape[3];
        uint32_t total_elements = batches * (channels_a + channels_b) * height * width;
        assert(output.shape[0] == batches);
        assert(output.shape[1] == channels_a + channels_b);
        assert(output.shape[2] == height && output.shape[3] == width);

        auto& cmd = GetCmd();
        cmd.bind(pipelines->concat);
        cmd.push(evk::Constant{
            a.buffer.GetReference(),
            b.buffer.GetReference(),
            output.buffer.GetReference(),
            batches,
            channels_a,
            channels_b,
            height,
            width,
            total_elements,
        });
        cmd.dispatch((total_elements + 255u) / 256u, 1u, 1u);
        cmd.barrier();
    }

    void nchw_to_rgb(Tensor& input, evk::Buffer& output, uint32_t width,
                     uint32_t height, uint32_t padded_width, uint32_t padded_height) {
        assert(input.shape.rank() == 4 && input.shape[0] == 1u && input.shape[1] == 3u);
        assert(input.shape[2] == padded_height && input.shape[3] == padded_width);
        assert(width <= padded_width && height <= padded_height);

        uint32_t pixel_count = width * height;
        auto& cmd = GetCmd();
        cmd.bind(pipelines->nchw_to_rgb);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            output.GetReference(),
            width,
            height,
            padded_width,
            padded_height,
        });
        cmd.dispatch((pixel_count + 255u) / 256u, 1u, 1u);
        cmd.barrier();
    }


    void gelu(Tensor& in, Tensor& out) {
        assert(in.shape.rank() == out.shape.rank());
        for (uint32_t i = 0; i < in.shape.rank(); ++i) {
            assert(in.shape[i] == out.shape[i]);
        }

        uint32_t totalElements = in.shape.count();

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->gelu);
        cmd.push(evk::Constant{
            in.buffer.GetReference(),
            out.buffer.GetReference(),
            totalElements,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    void gelu_backward(Tensor& grad_out, Tensor& in, Tensor& grad_in) {
        assert(grad_out.shape.rank() == in.shape.rank());
        assert(grad_in.shape.rank() == in.shape.rank());

        uint32_t totalElements = in.shape.count();

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->gelu_bwd);
        cmd.push(evk::Constant{
            grad_out.buffer.GetReference(),
            in.buffer.GetReference(),
            grad_in.buffer.GetReference(),
            totalElements,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.computeBarrier();
    }

    static float g_cross_entropy_grad_scale = 1.0f;
    void set_cross_entropy_grad_scale(float scale) { g_cross_entropy_grad_scale = scale; }

    void cross_entropy_loss(Tensor& logits, Tensor& targets, Tensor& grad, Tensor& result, Tensor* workspace) {
        assert(logits.shape.rank() == 2);
        assert(targets.shape.rank() == 1);
        assert(result.shape.rank() == 1 && result.shape[0] == 1);
        
        uint32_t totalPositions = logits.shape[0];
        uint32_t vocabSize = logits.shape[1];
        assert(targets.shape[0] == totalPositions);
        assert(grad.shape[0] == totalPositions && grad.shape[1] == vocabSize);

        assert(totalPositions < UINT32_MAX / 3u);
        uint32_t elements = 3u * (totalPositions + 1u);
        assert(!workspace || workspace->shape.count() >= elements);
        // Graph callers reuse graph scratch; direct calls retain a reusable FP16 buffer.
        if (!workspace && pipelines->cross_entropy_capacity < elements) {
            pipelines->cross_entropy_accum = evk::CreateBuffer({
                .size = uint64_t(elements) * sizeof(float16_t),
                .usage = evk::BufferUsage::Storage,
            });
            pipelines->cross_entropy_capacity = elements;
        }
        uint64_t accum = workspace ? workspace->buffer.GetReference() : pipelines->cross_entropy_accum.GetReference();

        auto& cmd = evk::ai::GetCmd();
        // Pass 1: count valid targets to derive global scaling
        cmd.bind(pipelines->cross_entropy_count);
        cmd.push(evk::Constant{
            targets.buffer.GetReference(),
            accum,
            totalPositions,
            vocabSize,
        });
        cmd.dispatch(1u, 1u, 1u);
        cmd.computeBarrier();

        // Pass 2: compute scaled gradients and per-row mean-loss terms.
        cmd.bind(pipelines->cross_entropy);
        cmd.push(evk::Constant{
            logits.buffer.GetReference(),
            targets.buffer.GetReference(),
            grad.buffer.GetReference(),
            accum,
            vocabSize,
            totalPositions,
            g_cross_entropy_grad_scale,
        });
        cmd.dispatch((std::min)(totalPositions, 65535u), 1u, (totalPositions + 65534u) / 65535u);
        cmd.computeBarrier();

        // Pass 3: Write mean loss
        cmd.bind(pipelines->cross_entropy_scale);
        cmd.push(evk::Constant{
            result.buffer.GetReference(),
            accum,
            totalPositions,
        });
        cmd.dispatch(1u, 1, 1);
        cmd.computeBarrier();
    }

    void embed(Tensor& embeddings, Tensor& indices, Tensor& out) {
        assert(embeddings.shape.rank() == 2);
        uint32_t vocab_size = embeddings.shape[0];
        uint32_t embed_dim = embeddings.shape[1];
        
        uint32_t num_indices = indices.shape.count();
        assert(out.shape.count() == num_indices * embed_dim);

        uint32_t totalElements = num_indices * embed_dim;

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->embed);
        cmd.push(evk::Constant{
            embeddings.buffer.GetReference(),
            indices.buffer.GetReference(),
            out.buffer.GetReference(),
            embed_dim,
            num_indices,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.computeBarrier();
    }

    void greedy_sample(Tensor& logits, Tensor& out_tokens,
                       uint32_t position,
                       uint16_t token_base,
                       uint16_t token_count) {
        assert(logits.shape.rank() == 3);
        assert(out_tokens.shape.rank() == 1);

        uint32_t batch_size = logits.shape[0];
        uint32_t seq_len = logits.shape[1];
        uint32_t vocab_size = logits.shape[2];

        assert(out_tokens.shape[0] == batch_size);
        assert(position < seq_len);
        assert(uint32_t(token_base) + uint32_t(token_count) <= vocab_size);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->greedy_sample);
        cmd.push(evk::Constant{
            logits.buffer.GetReference(),
            out_tokens.buffer.GetReference(),
            batch_size,
            seq_len,
            vocab_size,
            position,
            uint32_t(token_base),
            uint32_t(token_count),
        });
        cmd.dispatch(batch_size, 1, 1);
        cmd.computeBarrier();
    }

    void greedy_sample_rows(Tensor& logits, Tensor& out_tokens,
                            uint16_t token_base, uint16_t token_count) {
        assert(logits.shape.rank() >= 2u);
        assert(out_tokens.shape.rank() == 1u);
        uint32_t vocab_size = logits.shape[-1];
        uint32_t row_count = logits.shape.count() / vocab_size;
        assert(out_tokens.shape[0] == row_count);
        assert(uint32_t(token_base) + uint32_t(token_count) <= vocab_size);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->greedy_sample);
        cmd.push(evk::Constant{
            logits.buffer.GetReference(), out_tokens.buffer.GetReference(),
            row_count, 1u, vocab_size, 0u, uint32_t(token_base),
            uint32_t(token_count),
        });
        cmd.dispatch(row_count, 1, 1);
        cmd.computeBarrier();
    }

    void embed_backward(Tensor& grad_out, Tensor& indices, Tensor& grad_embeddings) {
        assert(grad_embeddings.shape.rank() == 2);
        uint32_t vocab_size = grad_embeddings.shape[0];
        uint32_t embed_dim = grad_embeddings.shape[1];
        
        uint32_t num_indices = indices.shape.count();
        assert(grad_out.shape.count() == num_indices * embed_dim);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->embed_bwd);
        cmd.push(evk::Constant{
            grad_out.buffer.GetReference(),
            indices.buffer.GetReference(),
            grad_embeddings.buffer.GetReference(),
            embed_dim,
            num_indices,
        });

        // Dispatch one workgroup per embedding dimension (sequential over indices to avoid races)
        cmd.dispatch(embed_dim, 1, 1);
        cmd.computeBarrier();
    }

    void apply_causal_mask(Tensor& scores, uint32_t window) {
        assert(scores.shape.rank() >= 2);
        uint32_t N = scores.shape[-1];
        assert(scores.shape[-2] == N);
        
        uint32_t batch = scores.shape.count() / (N * N);
        uint32_t totalElements = batch * N * N;

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->causal_mask);
        cmd.push(evk::Constant{
            scores.buffer.GetReference(),
            batch,
            N,
            window,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    // Position embedding addition: out = input + pos_emb (broadcast across batch)
    void position_add(Tensor& input, Tensor& pos_emb, Tensor& out,
                      uint32_t batch_size, uint32_t seq_len, uint32_t embed_dim) {
        uint32_t totalElements = batch_size * seq_len * embed_dim;

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->position_add);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            pos_emb.buffer.GetReference(),
            out.buffer.GetReference(),
            batch_size,
            seq_len,
            embed_dim,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    // Position embedding backward
    void position_add_backward(Tensor& grad_out, Tensor& grad_input, Tensor& grad_pos,
                               uint32_t batch_size, uint32_t seq_len, uint32_t embed_dim) {
        const uint32_t WORKGROUP_SIZE = 256u;
        
        // Mode 0: grad_input accumulation
        uint32_t totalElements = batch_size * seq_len * embed_dim;
        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->position_add_bwd);
        cmd.push(evk::Constant{
            grad_out.buffer.GetReference(),
            grad_input.buffer.GetReference(),
            grad_pos.buffer.GetReference(),
            batch_size,
            seq_len,
            embed_dim,
            0u, // mode = 0
        });
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();

        // Mode 1: grad_pos accumulation  
        uint32_t posElements = seq_len * embed_dim;
        cmd.bind(pipelines->position_add_bwd);
        cmd.push(evk::Constant{
            grad_out.buffer.GetReference(),
            grad_input.buffer.GetReference(),
            grad_pos.buffer.GetReference(),
            batch_size,
            seq_len,
            embed_dim,
            1u, // mode = 1
        });
        groupsX = (posElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    void gated_delta_projected_step(Tensor& projection, Tensor& positions,
                                    Tensor& state, Tensor& output,
                                    uint32_t head_count, float rope_base,
                                    float decay_bias) {
        assert(projection.shape.rank() == 3u && state.shape.rank() == 4u);
        assert(head_count > 0u);
        uint32_t batch_size = state.shape[0];
        uint32_t head_dim = state.shape[2];
        uint32_t model_dim = head_count * head_dim;
        uint32_t projection_stride = 3u * model_dim + 2u * head_count;
        assert(state.shape[1] == head_count && state.shape[3] == head_dim);
        assert(head_dim >= 1u && head_dim <= 32u &&
               (head_dim & (head_dim - 1u)) == 0u);
        assert(projection.shape.count() % (batch_size * projection_stride) == 0u);
        uint32_t row_count = projection.shape.count() / (batch_size * projection_stride);
        assert(positions.shape.count() == batch_size * row_count);
        assert(output.shape.count() == batch_size * row_count * model_dim);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->gated_delta_projected_step);
        cmd.push(evk::Constant{
            projection.buffer.GetReference(), positions.buffer.GetReference(),
            state.buffer.GetReference(), output.buffer.GetReference(),
            batch_size, row_count, model_dim, head_count, rope_base, decay_bias,
        });
        uint32_t heads_per_group = 32u / head_dim;
        cmd.dispatch(batch_size,
                     (head_count + heads_per_group - 1u) / heads_per_group,
                     1u);
        cmd.computeBarrier();
    }

    static uint32_t head_key_groups(uint32_t head_dim) {
        return (std::min)(head_dim, 32u / head_dim);
    }

    static evk::Pipeline& head_pipeline(evk::Pipeline (&variants)[2][6],
                                       const char* name, uint32_t head_dim, bool prepared) {
        assert(head_dim > 0u && head_dim <= 32u && std::has_single_bit(head_dim));
        auto& pipeline = variants[prepared][std::countr_zero(head_dim)];
        if (!pipeline) {
            pipeline = evk::CreatePipeline({
                .name = name,
                .CS = detail::load_embedded_shader(name),
                .constants = evk::Constant{head_dim, uint32_t(prepared)},
            });
        }
        return pipeline;
    }

    void gated_delta_projected(Tensor& projection, Tensor& output,
                               Tensor& state_history, uint32_t model_dim,
                               uint32_t head_count, float rope_base,
                               float decay_bias, Tensor* prepared_projection) {
        uint32_t batch_size = projection.shape[0];
        uint32_t sequence_length = projection.shape[1];
        assert(head_count > 0u && model_dim % head_count == 0u);
        uint32_t head_dim = model_dim / head_count;
        assert(head_dim >= 1u && head_dim <= 32u &&
               (head_dim & (head_dim - 1u)) == 0u);
        assert(projection.shape[2] == 3u * model_dim + 2u * head_count);
        assert(output.shape.count() == batch_size * sequence_length * model_dim);
        assert(state_history.shape.count() ==
               batch_size * sequence_length * head_count * head_dim * head_dim);
        auto& cmd = evk::ai::GetCmd();
        if (prepared_projection) {
            assert(head_dim >= 2u);
            assert(prepared_projection->shape.count() == projection.shape.count());
            assert(prepared_projection->buffer.GetReference() != projection.buffer.GetReference());
            cmd.bind(pipelines->gated_delta_prepare);
            cmd.push(evk::Constant{
                projection.buffer.GetReference(), prepared_projection->buffer.GetReference(),
                batch_size * sequence_length, sequence_length, model_dim,
                head_count, rope_base, decay_bias,
            });
            cmd.dispatch((batch_size * sequence_length * (model_dim / 2u) + 127u) / 128u, 1u, 1u);
            cmd.computeBarrier();
        }
        cmd.bind(head_pipeline(pipelines->gated_delta_projected,
                               "gated_delta_projected", head_dim, prepared_projection != nullptr));
        cmd.push(evk::Constant{
            (prepared_projection ? prepared_projection->buffer : projection.buffer).GetReference(),
            output.buffer.GetReference(),
            state_history.buffer.GetReference(), batch_size, sequence_length,
            model_dim, head_count, rope_base, decay_bias,
        });
        uint32_t value_lanes = (head_dim + 1u) / 2u;
        uint32_t key_groups = (std::min)(head_dim, 32u / value_lanes);
        uint32_t heads_per_group = 32u / (value_lanes * key_groups);
        cmd.dispatch(batch_size,
                     (head_count + heads_per_group - 1u) / heads_per_group, 1u);
        cmd.computeBarrier();
    }

    void gated_delta_projected_backward(
        Tensor& projection, Tensor& state_history, Tensor& grad_output,
        Tensor& grad_projection, uint32_t model_dim, uint32_t head_count,
        float rope_base, float decay_bias, uint32_t backward_chunk_size,
        Tensor* grad_state_boundaries, Tensor* prepared_projection) {
        uint32_t batch_size = projection.shape[0];
        uint32_t sequence_length = projection.shape[1];
        assert(sequence_length > 0u && head_count > 0u &&
               model_dim % head_count == 0u);
        uint32_t head_dim = model_dim / head_count;
        assert(head_dim >= 1u && head_dim <= 32u &&
               (head_dim & (head_dim - 1u)) == 0u);
        auto& cmd = evk::ai::GetCmd();
        uint32_t chunk_size = backward_chunk_size == 0u
            ? sequence_length
            : (std::min)(backward_chunk_size, sequence_length);
        uint32_t chunk_count =
            (sequence_length + chunk_size - 1u) / chunk_size;
        uint32_t heads_per_group = 32u / (head_dim * head_key_groups(head_dim));
        if (chunk_count > 1u) {
            assert(grad_state_boundaries &&
                   grad_state_boundaries->shape.count() ==
                       batch_size * chunk_count * head_count * head_dim * head_dim);
            cmd.bind(head_pipeline(pipelines->gated_delta_projected_bwd_boundaries,
                                   "gated_delta_projected_bwd_boundaries", head_dim, prepared_projection != nullptr));
            cmd.push(evk::Constant{
                (prepared_projection ? prepared_projection->buffer : projection.buffer).GetReference(),
                grad_output.buffer.GetReference(),
                grad_state_boundaries->buffer.GetReference(), batch_size,
                sequence_length, model_dim, head_count, rope_base, decay_bias,
                chunk_size,
            });
            cmd.dispatch(batch_size,
                         (head_count + heads_per_group - 1u) / heads_per_group,
                         1u);
            cmd.computeBarrier();
        }
        cmd.bind(head_pipeline(pipelines->gated_delta_projected_bwd,
                               "gated_delta_projected_bwd", head_dim, prepared_projection != nullptr));
        cmd.push(evk::Constant{
            (prepared_projection ? prepared_projection->buffer : projection.buffer).GetReference(),
            projection.buffer.GetReference(), state_history.buffer.GetReference(),
            grad_output.buffer.GetReference(), grad_projection.buffer.GetReference(),
            (grad_state_boundaries ? grad_state_boundaries->buffer
                                   : grad_projection.buffer).GetReference(),
            batch_size, sequence_length, model_dim, head_count,
            rope_base, decay_bias, chunk_size,
        });
        uint32_t gradient_heads_per_group = 32u / head_dim;
        cmd.dispatch(batch_size * chunk_count,
                     (head_count + gradient_heads_per_group - 1u) / gradient_heads_per_group, 1u);
        cmd.computeBarrier();
    }

    void rope(Tensor& input, Tensor& out,
              uint32_t batch_size, uint32_t seq_len, uint32_t embed_dim,
              float rotary_base, float position_scale, float position_offset) {
        assert((embed_dim % 2u) == 0u);
        uint32_t totalPairs = batch_size * seq_len * (embed_dim / 2u);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->rope);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            out.buffer.GetReference(),
            batch_size,
            seq_len,
            embed_dim,
            rotary_base,
            position_scale,
            position_offset,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalPairs + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    void rope_backward(Tensor& grad_out, Tensor& grad_input,
                       uint32_t batch_size, uint32_t seq_len, uint32_t embed_dim,
                       float rotary_base, float position_scale, float position_offset) {
        assert((embed_dim % 2u) == 0u);
        uint32_t totalPairs = batch_size * seq_len * (embed_dim / 2u);

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->rope_bwd);
        cmd.push(evk::Constant{
            grad_out.buffer.GetReference(),
            grad_input.buffer.GetReference(),
            batch_size,
            seq_len,
            embed_dim,
            rotary_base,
            position_scale,
            position_offset,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalPairs + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    // In-place scale: buffer *= scale
    void scale(Tensor& tensor, float scale_factor) {
        uint32_t totalElements = tensor.shape.count();

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->scale);
        cmd.push(evk::Constant{
            tensor.buffer.GetReference(),
            scale_factor,
            totalElements,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    // Zero out a tensor on GPU
    void zero(Tensor& tensor, bool barrier) {
        uint32_t totalElements = tensor.shape.count();

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->zero);
        cmd.push(evk::Constant{
            tensor.buffer.GetReference(),
            totalElements,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (totalElements + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        if (barrier) {
            cmd.barrier();
        }
    }

    // Sum across batch dimension: out[i] += sum_b(input[b, i])
    void sum_batch(Tensor& input, Tensor& output, uint32_t batch_count, uint32_t size_per_batch,
                   bool accumulate) {
        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->sum_batch);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            output.buffer.GetReference(),
            batch_count,
            size_per_batch,
            accumulate ? 1u : 0u,
        });

        const uint32_t WORKGROUP_SIZE = 256u;
        uint32_t groupsX = (size_per_batch + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        cmd.dispatch(groupsX, 1, 1);
        cmd.barrier();
    }

    // RMS Normalization forward: out = input / sqrt(mean(input^2) + eps)
    // input: (*, D) where * is any batch dimensions, D is the last dimension to normalize
    void rms_norm(Tensor& input, Tensor& output, float eps) {
        assert(input.shape.rank() == output.shape.rank());
        for (uint32_t i = 0; i < input.shape.rank(); ++i) {
            assert(input.shape[i] == output.shape[i]);
        }

        uint32_t D = input.shape[-1];
        uint32_t outerCount = input.shape.count() / D;

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->rms_norm);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            output.buffer.GetReference(),
            eps,
            D,
            outerCount,
        });

        // 4 rows per workgroup
        cmd.dispatch((outerCount + 3u) / 4u, 1, 1);
        cmd.computeBarrier();
    }

    // RMS Normalization backward
    // Gradient: dL/dx_i = (g_i - y_i * dot(g,y) / D) / rms
    // Accumulates into grad_input
    void rms_norm_backward(Tensor& input, Tensor& grad_out, Tensor& grad_input, float eps) {
        assert(input.shape.rank() == grad_out.shape.rank());
        assert(input.shape.rank() == grad_input.shape.rank());

        uint32_t D = input.shape[-1];
        uint32_t outerCount = input.shape.count() / D;

        auto& cmd = evk::ai::GetCmd();
        cmd.bind(pipelines->rms_norm_bwd);
        cmd.push(evk::Constant{
            input.buffer.GetReference(),
            grad_out.buffer.GetReference(),
            grad_input.buffer.GetReference(),
            eps,
            D,
            outerCount,
        });

        // 4 rows per workgroup
        cmd.dispatch((outerCount + 3u) / 4u, 1, 1);
        cmd.computeBarrier();
    }
}
