// Multiplies square matrices of single precision with n rows, a multiple of 64.
//
// A group computes 64 x 64 elements, and each thread 8 rows of 4 columns. Threads would
// read the same elements many times, so the group first copies a block of 32 columns of `a`
// and 32 rows of `b` to its memory. Every access is a vector.

struct Args {
    uint4 grid;
    uint64_t a, b, c;
    uint n;
};

[[vk::push_constant]] Args args;

static const uint TILE = 64;
static const uint BLOCK = 32;
static const uint ROWS = 8;
static const uint THREADS = 128;
static const uint SIZE = TILE * BLOCK / 4;

groupshared float4 A[SIZE];
groupshared float4 B[SIZE];

[numthreads(THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    uint n = args.n;
    uint row = thread / 16 * ROWS;
    uint col = thread % 16;

    uint64_t a = args.a + group.y * TILE * n * 4;
    uint64_t b = args.b + group.x * TILE * 4;
    float4 sum[ROWS] = {(float4)0, (float4)0, (float4)0, (float4)0,
                        (float4)0, (float4)0, (float4)0, (float4)0};

    for (uint k = 0; k < n; k += BLOCK) {
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint e = thread; e < SIZE; e += THREADS) {
            uint at = e / 8 * n + k + e % 8 * 4;
            A[e] = vk::RawBufferLoad<float4>(a + at * 4, 4);
            at = (k + e / 16) * n + e % 16 * 4;
            B[e] = vk::RawBufferLoad<float4>(b + at * 4, 4);
        }

        GroupMemoryBarrierWithGroupSync();

        for (uint u = 0; u < BLOCK; u += 4) {
            float4 y[4];

            [unroll] for (uint j = 0; j < 4; j++)
                y[j] = B[(u + j) * 16 + col];

            [unroll] for (uint i = 0; i < ROWS; i++) {
                float4 x = A[(row + i) * 8 + u / 4];

                [unroll] for (uint j = 0; j < 4; j++)
                    sum[i] = mad(x[j], y[j], sum[i]);
            }
        }
    }

    uint64_t c = args.c + ((group.y * TILE + row) * n + group.x * TILE + col * 4) * 4;

    [unroll] for (uint r = 0; r < ROWS; r++)
        vk::RawBufferStore<float4>(c + r * n * 4, sum[r], 4);
}
