/* body.h - Kernels that are being built.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YO_BODY_H
#define YO_BODY_H

#include "core.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

typedef struct yo_value yo_value_t;
typedef struct yo_frame yo_frame_t;

/* What all functions of a context share.  */
struct yo_ir
{
    mlir::MLIRContext mlir;
    uint64_t naxes = 0;
    uint32_t nkerns = 0;

    yo_ir ();
};

/* A value.  If it is the whole of an argument or a variable, this is the number
   of its place, and else -1.  */
struct yo_value
{
    mlir::Value v;
    yo_type_t type;
    int32_t place;
};

/* A loop or a condition that has not ended yet.  */
struct yo_frame
{
    mlir::Operation *op;
    mlir::Value cond; /* What decides about the first iteration, or null.  */
    llvm::SmallVector<mlir::Value, 0> before; /* What was in all places.  */
    llvm::SmallVector<mlir::Value, 0> then;   /* And after the first block.  */
    yo_val_t step = {}, last = {}; /* The iteration, and a dynamic limit.  */
    bool haselse = false;
};

struct yo_body
{
    yo_ir_t &ir;
    mlir::OpBuilder b;
    mlir::Location loc;
    mlir::FunctionOpInterface func;
    mlir::Block *block = nullptr;
    std::string fault; /* The first mistake.  */
    yo_type_t result = 0;
    uint32_t tag; /* What the upper bits of its values are.  */
    bool iskernel;
    bool isclosed = false;

    llvm::SmallVector<yo_arginfo_t, 0> args;
    llvm::SmallVector<yo_value_t, 0> vals;

    /* What is in the arguments and the variables now.  Each store makes a new
       tensor.  */
    llvm::SmallVector<mlir::Value, 0> places;
    llvm::SmallVector<yo_frame_t, 0> open;
    llvm::SmallVector<yo_limit_t, 0> limits;

    yo_body (yo_ir_t &ir, bool iskernel)
        : ir (ir), b (&ir.mlir), loc (b.getUnknownLoc ()),
          tag (ir.nkerns++ % 255 + 1), iskernel (iskernel)
    {
    }
};

/* End F, so that it can be compiled or called.  Return 0 if it has no
   mistakes.  */
int yo_kclose (yo_kern_t *f);

/* Return the state of MLIR of a context.  */
yo_ir_t &yo_irof (yo_ctx_t *c);

#endif /* YO_BODY_H */
