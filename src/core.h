/* What is behind the opaque types of the interface.
   SPDX-License-Identifier: MIT  */

#ifndef YO_CORE_H
#define YO_CORE_H

#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "mlir/IR/BuiltinOps.h"

#include "dev.h"
#include "ir.h"
#include "plan.h"
#include "yopi.h"

/* A value of the program.  */
struct yo_ten {
    yo_def *def;
    yo_dtype type;

    /* The value, unless this is the whole of a place.  Then it is the present
       value of that place.  */
    mlir::Value value;

    /* The number of the place that this is, or is an element of, or -1.  */
    int place = -1;

    /* The position in the place, for elements.  */
    bool element = false;
    llvm::SmallVector<mlir::Value> index;
};

namespace yo {

/* Memory of a kernel: an argument or a variable.  Its elements are a tensor
   that each store replaces by a new one.  */
struct Place {
    yo_dtype type;
    mlir::Value now;
};

/* A loop that has not ended yet.  */
struct Loop {
    ForOp op;
    size_t places;
};

} // namespace yo

struct yo_def {
    yo_ctx *ctx;
    bool iskern;

    /* The yo.def or yo.kern, its first block, and the end of the block that
       grows.  */
    mlir::FunctionOpInterface func;
    mlir::Block *body;
    mlir::OpBuilder build;

    /* Whether nothing can be added any more.  */
    bool closed = false;

    /* The first mistake, or an empty text.  */
    std::string fault;

    /* The type of the result, or 0.  */
    yo_dtype result = 0;

    std::vector<yo_dtype> args;
    std::vector<yo::Place> places;
    std::vector<yo::Loop> loops;
    std::deque<yo_ten> values;

    /* The compiled kernel, which the context owns.  */
    yo::Program *program = nullptr;

    yo_def(yo_ctx *c, bool iskern);
};

struct yo_buf {
    yo_ctx *ctx;
    yo_dtype type;
    llvm::SmallVector<int64_t, 4> shape;
    size_t size;
    void *memory;
};

struct yo_ctx {
    mlir::MLIRContext mlir;
    mlir::OwningOpRef<mlir::ModuleOp> module;
    std::unique_ptr<yo::Device> device;

    std::deque<yo_def> defs;
    std::vector<std::unique_ptr<yo_buf>> bufs;
    std::vector<std::unique_ptr<yo::Program>> programs;

    /* Memory for the temporary values of launches.  All kernels share it, as
       they run one after another.  */
    void *arena = nullptr;
    size_t arenasize = 0;

    /* The number of axes so far, which is the identity of the next.  */
    uint64_t axes = 0;

    yo_ctx();
    ~yo_ctx();
};

namespace yo {

/* Return the type of the dialect for T, or null if T is not valid.  */
mlir::Type typeof(mlir::MLIRContext *c, yo_dtype t);

/* Return the bits that an element of type T takes in memory.  */
unsigned storebits(yo_dtype t);

/* Return the bytes of a tensor in memory, or 0 if there are too many.  */
size_t bytesof(yo_dtype t, llvm::ArrayRef<int64_t> shape);

/* Record a mistake in D, which may be NULL, and return NULL.  */
YO_COLD YO_PRINTF(2, 3) yo_ten *wrong(yo_def *d, const char *format, ...);

/* Return a new value of D.  */
yo_ten *newten(yo_def *d, yo_dtype t, mlir::Value v);

/* Return the present value of T as it is used by operations.  */
mlir::Value valueof(yo_ten *t);

/* Return D if operations can be added to it, and NULL otherwise.  */
yo_def *opened(yo_def *d);

/* Return the definition that the N values IN belong to, or NULL if one of them
   is NULL or cannot be used now.  */
yo_def *common(int n, yo_ten *const *in);

/* End the definition D.  Return 0, or -1 if it has a mistake.  */
int closedef(yo_def *d);

} // namespace yo

#endif /* YO_CORE_H */
