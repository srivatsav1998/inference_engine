#include "mathOps.hpp"

#include "taskQueue.hpp"
#include "tensorView.hpp"

#include <arm_neon.h>
#include <numbers>

namespace {

// ---------------------------------------------------------------------------------------------
// MatMul kernels. Each one computes rows [startI, endI) of O = A * B for *effective* operands:
// A is [M, K], B is [K, N], O is [M, N]. Transposes are already folded into the strides by
// matMul2D_out, so a kernel never sees a transpose flag, only strides.
// ---------------------------------------------------------------------------------------------
using MatMulKernel = void (*)(const TensorView& A, const TensorView& B, TensorView& O,
                              size_t startI, size_t endI);

// Vectorizes along N: row i of O accumulates A(i, j) * (row j of B), with A(i, j) broadcast.
// Requires B and O to have unit stride along N. A is read one scalar at a time, so any strides work.
void matMulVecN(const TensorView& A, const TensorView& B, TensorView& O, size_t startI,
                size_t endI) {
    assert(B.stride()[1] == 1 && O.stride()[1] == 1 && "matMulVecN: B and O need unit stride along N");
    const size_t K = A.shape()[1];
    const size_t N = O.shape()[1];

    for (size_t i = startI; i < endI; ++i) {
        float* a_base = &A(i, 0);
        size_t a_stride = A.stride()[1];

        float* o_base = &O(i, 0);
        size_t o_stride = O.stride()[1];

        for (size_t j = 0; j < K; ++j) {
            float* a_pos = a_base + a_stride * j;
            float32x4_t a_vec = vld1q_dup_f32(a_pos);
            size_t k = 0;

            float* b_base = &B(j, k);
            size_t b_stride = B.stride()[1];

            if (j == 0) {
                float* o_pos;
                size_t k = 0;
                for (; k + 4 <= N; k += 4) {
                    o_pos = o_base + o_stride * k;
                    float32x4_t temp = vdupq_n_f32(0.0f);
                    vst1q_f32(o_pos, temp);
                }

                for (; k < N; ++k) {
                    o_pos = o_base + o_stride * k;
                    *o_pos = 0;
                }
            }

            for (; k + 4 <= N; k += 4) {
                float* b_pos = b_base + b_stride * k;
                float32x4_t b_vec = vld1q_f32(b_pos);

                float* o_pos = o_base + o_stride * k;

                float32x4_t o_vec = vld1q_f32(o_pos);
                o_vec = vmlaq_f32(o_vec, a_vec, b_vec);
                vst1q_f32(o_pos, o_vec);
            }

            for (; k < N; ++k) {
                float* o_pos = o_base + o_stride * k;
                float* b_pos = b_base + b_stride * k;

                if (j == 0) {
                    *o_pos = *a_pos * *b_pos;
                } else {
                    *o_pos += *a_pos * *b_pos;
                }
            }
        }
    }
}

// Vectorizes along K: O(i, k) = dot(row i of A, column k of B), both contiguous over K.
// Requires A and B to have unit stride along K. O is written one scalar at a time, so any strides work.
void matMulVecK(const TensorView& A, const TensorView& B, TensorView& O, size_t startI,
                size_t endI) {
    assert(A.stride()[1] == 1 && B.stride()[0] == 1 && "matMulVecK: A and B need unit stride along K");
    const size_t K = A.shape()[1];
    const size_t N = O.shape()[1];

    for (size_t i = startI; i < endI; ++i) {
        float* o_base = &O(i, 0);
        size_t o_stride = O.stride()[1];

        for (size_t k = 0; k < N; ++k) {
            float sum = 0.0f;
            size_t j = 0;

            float* a_base = &A(i, j);
            size_t a_stride = A.stride()[1];

            float* b_base = &B(j, k);
            size_t b_stride = B.stride()[0];

            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);
            for (; j + 16 <= K; j += 16) {
                float* a_pos = a_base + a_stride * j;
                float* b_pos = b_base + b_stride * j;

                float32x4_t a_vec = vld1q_f32(a_pos);
                float32x4_t b_vec = vld1q_f32(b_pos);
                acc0 = vmlaq_f32(acc0, a_vec, b_vec);

                a_pos += 4;
                b_pos += 4;

                a_vec = vld1q_f32(a_pos);
                b_vec = vld1q_f32(b_pos);
                acc1 = vmlaq_f32(acc1, a_vec, b_vec);

                a_pos += 4;
                b_pos += 4;

                a_vec = vld1q_f32(a_pos);
                b_vec = vld1q_f32(b_pos);
                acc2 = vmlaq_f32(acc2, a_vec, b_vec);

                a_pos += 4;
                b_pos += 4;

                a_vec = vld1q_f32(a_pos);
                b_vec = vld1q_f32(b_pos);
                acc3 = vmlaq_f32(acc3, a_vec, b_vec);
            }

            for (; j + 4 <= K; j += 4) {
                float* a_pos = a_base + a_stride * j;
                float* b_pos = b_base + b_stride * j;

                float32x4_t a_vec = vld1q_f32(a_pos);
                float32x4_t b_vec = vld1q_f32(b_pos);
                acc0 = vmlaq_f32(acc0, a_vec, b_vec);
            }

            sum = vaddvq_f32(acc0) + vaddvq_f32(acc1) + vaddvq_f32(acc2) + vaddvq_f32(acc3);

            for (; j < K; ++j) {
                float* a_pos = a_base + a_stride * j;
                float* b_pos = b_base + b_stride * j;
                sum += *a_pos * *b_pos;
            }

            float* o_pos = o_base + o_stride * k;
            *o_pos = sum;
        }
    }
}

// Scalar fallback: correct for any strides on A, B and O.
void matMulGeneral(const TensorView& A, const TensorView& B, TensorView& O, size_t startI,
                   size_t endI) {
    const size_t K = A.shape()[1];
    const size_t N = O.shape()[1];

    for (size_t i = startI; i < endI; ++i) {
        float* a_base = &A(i, 0);
        size_t a_stride = A.stride()[1];

        for (size_t j = 0; j < K; ++j) {
            float* a_pos = a_base + a_stride * j;

            float* b_base = &B(j, 0);
            size_t b_stride = B.stride()[1];

            float* o_base = &O(i, 0);
            size_t o_stride = O.stride()[1];

            for (size_t k = 0; k < N; ++k) {
                float* b_pos = b_base + b_stride * k;
                float* o_val = o_base + o_stride * k;
                if (j == 0) {
                    *o_val = *a_pos * *b_pos;
                } else {
                    *o_val += *a_pos * *b_pos;
                }
            }
        }
    }
}

// Picks a kernel from the effective strides alone. Each fast kernel's requirements are checked
// here as real conditions (not asserts), so release builds never run a kernel on a layout it
// can't handle.
MatMulKernel selectMatMulKernel(const TensorView& A, const TensorView& B, const TensorView& O) {
    if (B.stride()[1] == 1 && O.stride()[1] == 1) {
        return matMulVecN;
    }
    if (A.stride()[1] == 1 && B.stride()[0] == 1) {
        return matMulVecK;
    }
    return matMulGeneral;
}

} // namespace

void matMul2D_out(const TensorView& A, const TensorView& B, bool transposeA, bool transposeB,
                  TensorView& O) {
    assert(O.get() != A.get() && O.get() != B.get() &&
           "matMul2D_out: output buffer cannot alias input buffers");

    const auto& a_shape = A.shape();
    const auto& b_shape = B.shape();
    const auto& o_shape = O.shape();

    size_t M = transposeA ? a_shape[1] : a_shape[0];
    size_t K_A = transposeA ? a_shape[0] : a_shape[1];
    size_t K_B = transposeB ? b_shape[1] : b_shape[0];
    size_t N = transposeB ? b_shape[0] : b_shape[1];

    assert(K_A == K_B && "matMul2D_out: inner dimensions must match");
    assert(o_shape[0] == M && o_shape[1] == N && "matMul2D_out: output shape mismatch");

    size_t K = K_A;

    // A transpose is just the same memory with shape and strides swapped.
    const TensorView effA =
        transposeA ? TensorView(A.get(), {M, K}, {A.stride()[1], A.stride()[0]}, 0) : A;
    const TensorView effB =
        transposeB ? TensorView(B.get(), {K, N}, {B.stride()[1], B.stride()[0]}, 0) : B;

    const MatMulKernel kernel = selectMatMulKernel(effA, effB, O);

    auto numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) {
        // hardware_concurrency can sometimes return 0 when not implemented correctly.
        numThreads = 4; // fall back value
    }

    auto action = [kernel, &effA, &effB, &O](size_t startI, size_t endI) {
        kernel(effA, effB, O, startI, endI);
    };

    auto totalIters = o_shape[0];

    if (totalIters <= 4) {
        // lower totalIters value doesn't justify the massive overhead of a threadpool
        // hence execute and return early
        action(0, totalIters);
        return;
    }

    auto chunkSize = (totalIters + numThreads - 1) / numThreads;

    auto& taskQueue = TaskQueue::getInstance();

    for (unsigned int i = 0; i < numThreads; ++i) {
        // for every thread compute start and end
        size_t startIdx = i * chunkSize;
        size_t endIdx = (i + 1) * chunkSize;

        if (startIdx >= totalIters) {
            // extra threads - do nothing in this case
            continue;
        }

        if (endIdx > totalIters) {
            endIdx = totalIters;
        }

        taskQueue.enqueueTask([&action, startIdx, endIdx] { action(startIdx, endIdx); });
    }

    std::unique_lock lck(taskQueue.tasksCntMutex_);
    taskQueue.tasksCntCv_.wait(lck, [&taskQueue] { return taskQueue.tasksCnt_.load() == 0; });
}

void add2D_out(const TensorView& A, const TensorView& B, TensorView& O) {
    auto a_shape = A.shape();
    auto b_shape = B.shape();
    auto o_shape = O.shape();

    // ensure that matrix addition is possible
    assert(a_shape[0] == b_shape[0] && a_shape[1] == b_shape[1] &&
           "Provided matrices are not compatible for add operation");
    assert(a_shape == o_shape && "add2D_out: output shape must match input shape");

    if (A.get() == O.get()) {
        assert(A.stride() == O.stride() &&
               "In-place add2D_out requires identical strides between A and O");
    }
    if (B.get() == O.get()) {
        assert(B.stride() == O.stride() &&
               "In-place add2D_out requires identical strides between B and O");
    }

    for (size_t i = 0; i < a_shape[0]; ++i) {
        for (size_t j = 0; j < a_shape[1]; ++j) {
            O(i, j) = A(i, j) + B(i, j);
        }
    }
}

void add1DTo2D_out(const TensorView& A, const TensorView& b, TensorView& O) {
    // output shape will be same as A
    auto a_shape = A.shape();
    auto b_shape = b.shape();
    auto o_shape = O.shape();

    assert(a_shape[1] == b_shape[1] && "The columns are not equal");
    assert(a_shape == o_shape && "add1DTo2D_out: output shape must match input A shape");

    if (A.get() == O.get()) {
        assert(A.stride() == O.stride() &&
               "In-place add1DTo2D_out requires identical strides between A and O");
    }

    for (size_t i = 0; i < a_shape[0]; ++i) {
        for (size_t j = 0; j < a_shape[1]; ++j) {
            O(i, j) = A(i, j) + b(0, j);
        }
    }
}

void gelu_out(const TensorView& A, TensorView& O) {
    auto a_shape = A.shape();
    auto o_shape = O.shape();

    assert(a_shape == o_shape && "gelu_out: input and output shapes must match");
    if (A.get() == O.get()) {
        assert(A.stride() == O.stride() && "In-place gelu_out requires identical strides");
    }

    const float prefix = sqrt(2 / std::numbers::pi_v<float>);

    auto gelu_op = [&prefix](float x) {
        return 0.5 * x * (1.0 + tanh(prefix * (x + (0.044715 * x * x * x))));
    };

    for (size_t i = 0; i < a_shape[0]; ++i) {
        for (size_t j = 0; j < a_shape[1]; ++j) {
            O(i, j) = gelu_op(A(i, j));
        }
    }
}

void softmax_out(const TensorView& A, TensorView& O) {
    // for softmax - the input can be a matrix
    auto a_shape = A.shape();
    auto o_shape = O.shape();

    assert(a_shape == o_shape && "softmax_out: input and output shapes must match");
    if (A.get() == O.get()) {
        assert(A.stride() == O.stride() && "In-place softmax_out requires identical strides");
    }

    for (size_t i = 0; i < a_shape[0]; ++i) {
        // Apply softmax logic for every row
        float maxVal = A(i, 0);
        for (size_t j = 0; j < a_shape[1]; ++j) {
            maxVal = std::max(maxVal, A(i, j));
        }

        float totalSum = 0;
        for (size_t j = 0; j < a_shape[1]; ++j) {
            O(i, j) = std::exp(A(i, j) - maxVal);
            totalSum += O(i, j);
        }

        for (size_t j = 0; j < a_shape[1]; ++j) {
            O(i, j) /= totalSum;
        }
    }
}

void layerNorm_out(const TensorView& X, const TensorView& weight, const TensorView& bias,
                   TensorView& O) {
    auto out_shape = X.shape();
    auto o_shape = O.shape();

    assert(out_shape == o_shape && "layerNorm_out: output shape must match input X shape");
    if (X.get() == O.get()) {
        assert(X.stride() == O.stride() && "In-place layerNorm_out requires identical strides");
    }

    for (size_t i = 0; i < out_shape[0]; ++i) {
        // for every row
        // find the mean value
        float rowTotal = 0;
        for (size_t j = 0; j < out_shape[1]; ++j) {
            rowTotal += X(i, j);
        }
        auto rowMean = rowTotal / out_shape[1];

        // find the variance
        rowTotal = 0;
        for (size_t j = 0; j < out_shape[1]; ++j) {
            rowTotal += ((X(i, j) - rowMean) * (X(i, j) - rowMean));
        }
        auto rowVariance = rowTotal / out_shape[1];

        // Normalizing the value
        for (size_t j = 0; j < out_shape[1]; ++j) {
            auto normalizedVal = (X(i, j) - rowMean) / sqrt(rowVariance + 0.00001);
            O(i, j) = weight(0, j) * normalizedVal + bias(0, j);
        }
    }
}

void eleMul2D_out(const TensorView& X, float val, TensorView& O) {
    auto x_shape = X.shape();
    auto o_shape = O.shape();

    assert(x_shape == o_shape && "eleMul2D_out: input and output shapes must match");
    if (X.get() == O.get()) {
        assert(X.stride() == O.stride() && "In-place eleMul2D_out requires identical strides");
    }

    for (size_t i = 0; i < x_shape[0]; ++i) {
        for (size_t j = 0; j < x_shape[1]; ++j) {
            O(i, j) = X(i, j) * val;
        }
    }
}
