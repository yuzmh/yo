/* comp.cc - Runs the stages of the compiler.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "body.h"
#include "ir/ir.h"
#include "llvm-c/Core.h"
#include "llvm/Support/CachePruning.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/xxhash.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/AllInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorInferTypeOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"
#include "mlir/Dialect/X86/X86Dialect.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "pass/pass.h"
#include "stamp.h"
#include <cstdlib>

using namespace mlir;

namespace yo
{

namespace
{

/* Return a module with a copy of the kernel K.  The numbers of its axes do not
   depend on what else is in the context, but they keep their order, which is
   the order of loops.  */
OwningOpRef<ModuleOp>
isolate (yo_body_t &k)
{
    OwningOpRef<ModuleOp> mod = ModuleOp::create (k.loc);
    Operation *copy = k.func->clone ();
    SmallVector<uint64_t> ids;

    mod->push_back (copy);
    copy->walk ([&] (AxisOp axis) { ids.push_back (axis.getId ()); });

    llvm::sort (ids);
    ids.erase (llvm::unique (ids), ids.end ());

    copy->walk (
        [&] (AxisOp axis)
        {
            axis.setId (llvm::lower_bound (ids, axis.getId ()) - ids.begin ());
        });

    return mod;
}

/* Set KEY to the key of MOD compiled for TARGET.  Equal kernels have the
   same key in all processes.  */
void
set_key (uint64_t key[2], ModuleOp mod, const yo_target_t &target)
{
    std::string text;

    llvm::raw_string_ostream stream (text);
    unsigned major, minor, patch;

    LLVMGetVersion (&major, &minor, &patch);

    stream << YO_STAMP << '|' << major << '.' << minor << '.' << patch << '|'
           << target.hash << '|' << target.vectorbits << '|' << target.l1 << '|'
           << target.l2 << '|' << target.l3 << '|' << target.cores << '|';

    mod.print (stream, OpPrintingFlags ().elideLargeElementsAttrs (INT64_MAX));

    llvm::XXH128_hash_t hash = llvm::xxh3_128bits (ArrayRef (
        reinterpret_cast<const uint8_t *> (text.data ()), text.size ()));

    key[0] = hash.high64;
    key[1] = hash.low64;
}

/* What changes a module or a function for a device.  */
template <typename op_t>
using change_t = LogicalResult (op_t op, const yo_target_t &target);

/* The devices that need a stage.  */
enum
{
    oncpu = 1,
    ongpu = 2,
    onall = oncpu | ongpu
};

/* A stage of the compiler, which has one of these: a change of the module, a
   change of each function, or a function that makes a pass of MLIR, for the
   module or, if ISNESTED, for each function.  */
struct stage
{
    change_t<ModuleOp> *mod = nullptr;
    change_t<func::FuncOp> *func = nullptr;

    std::unique_ptr<Pass> (*make) () = nullptr;
    bool isnested = false;
    int devices = onall;
};

typedef struct stage stage_t;

/* Return a pass that simplifies all operations.  */
std::unique_ptr<Pass>
simplify ()
{
    return createCanonicalizerPass ();
}

/* Return a pass that joins equal operations.  */
std::unique_ptr<Pass>
join ()
{
    return createCSEPass ();
}

/* Return a pass that moves out of loops what is the same in all iterations.  */
std::unique_ptr<Pass>
hoist ()
{
    return createLoopInvariantCodeMotionPass ();
}

/* clang-format off */

/* From the operations of the user to loops on tensors.  */
constexpr stage_t highstages[] = {
    { .mod = check_types },
    { .mod = lower_to_linalg },
    { .make = simplify },
    { .make = join },
    { .func = fuse_loops },
    { .func = separate_sums },
    { .func = count_bits },
    { .func = pack_operands },
    { .func = split_sums },
    { .func = widen_sums },
    { .make = join },
};

/* From there to steps, whose loops are cut for the device.  */
constexpr stage_t stepstages[] = {
    { .mod = cut_steps },
    { .mod = bufferize_kernels },
    { .func = distribute_items, .devices = ongpu },
    { .func = tile_loops, .devices = oncpu },
};

/* From there to loops on vectors in memory, for each step alone.  */
constexpr stage_t loopstages[] = {
    { .make = join, .isnested = true },
    { .func = vectorize_loops },
    { .make = simplify, .isnested = true },
    { .func = bufferize_steps },
    { .make = simplify, .isnested = true },
    { .make = join, .isnested = true },
    { .func = flatten_loops },
    { .make = simplify, .isnested = true },
    { .func = lower_math },
    { .make = hoist, .isnested = true },
    { .func = pack_bits },
    { .func = split_vectors },
    { .func = pair_products, .devices = oncpu },
};

/* clang-format on */

/* A change as a pass of MLIR.  */
template <typename op_t>
struct change_pass : PassWrapper<change_pass<op_t>, OperationPass<op_t>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID (change_pass)

    change_t<op_t> *change;
    const yo_target_t &target;

    change_pass (change_t<op_t> *change, const yo_target_t &target)
        : change (change), target (target)
    {
    }

    /* Do the change for one operation.  */
    void
    runOnOperation () final
    {
        if (failed (change (this->getOperation (), target)))
            this->signalPassFailure ();
    }
};

/* Run STAGES on MOD.  NAME is for YO_DUMP.  */
LogicalResult
run_stages (ModuleOp mod, const char *name, ArrayRef<stage_t> stages,
            const yo_target_t &target)
{
    PassManager pm (mod.getContext ());

    pm.enableVerifier (yo_flag ("YO_VERIFY"));

    for (const stage_t &s : stages)
    {
        if (!(s.devices & (target.isgpu ? ongpu : oncpu)))
            continue;

        if (s.mod)
            pm.addPass (
                std::make_unique<change_pass<ModuleOp>> (s.mod, target));
        else if (s.func)
            pm.addNestedPass<func::FuncOp> (
                std::make_unique<change_pass<func::FuncOp>> (s.func, target));
        else if (s.isnested)
            pm.addNestedPass<func::FuncOp> (s.make ());
        else
            pm.addPass (s.make ());
    }

    LogicalResult done = pm.run (mod);

    dump (mod, name);

    return done;
}

/* Compile the steps of MOD to the object files of D.  */
LogicalResult
compile_steps (ModuleOp mod, const yo_target_t &target, draft_t &d)
{
    MLIRContext &c = *mod.getContext ();
    unsigned count = target.isgpu ? yo_numcores () : target.cores;

    if (d.steps.size () < 2 || count < 2)
        return failure (failed (run_stages (mod, "loop", loopstages, target))
                        || failed (emit_objects (mod, target, d)));

    /* These threads only exist while a kernel is compiled.  */
    llvm::DefaultThreadPool pool (llvm::hardware_concurrency (count));

    c.setThreadPool (pool);

    LogicalResult done = run_stages (mod, "loop", loopstages, target);

    if (succeeded (done))
        done = emit_objects (mod, target, d);

    c.disableMultithreading ();

    return done;
}

/* Compile MOD for TARGET to D.  */
LogicalResult
compile (ModuleOp mod, const yo_target_t &target, draft_t &d)
{
    dump (mod, "yo");
    mod.getContext ()->loadAllAvailableDialects ();

    if (failed (run_stages (mod, "linalg", highstages, target))
        || failed (run_stages (mod, "step", stepstages, target)))
        return failure ();

    /* What is left of the kernel itself becomes commands.  */
    auto kern = *llvm::find_if (mod.getOps<func::FuncOp> (), [] (auto func)
                                { return !func->hasAttr (mark::step); });

    if (failed (write_commands (kern, target, d)))
        return failure ();

    for (Operation &op : llvm::make_early_inc_range (*mod.getBody ()))
        if (!op.hasAttr (mark::step))
            op.erase ();

    return d.steps.empty () ? success () : compile_steps (mod, target, d);
}

/* Compile MOD, and report problems as the last error.  */
LogicalResult
compile_new (ModuleOp mod, const yo_target_t &target, draft_t &d)
{
    std::string text;

    /* The first error is the cause of others.  */
    auto keep = [&] (Diagnostic &problem)
    {
        if (problem.getSeverity () == DiagnosticSeverity::Error
            && text.empty ())
            text = problem.str ();
    };

    ScopedDiagnosticHandler handler (mod.getContext (), keep);

    yo_fail ("%s", "");

    if (succeeded (compile (mod, target, d)))
        return success ();

    if (!text.empty ())
        yo_fail ("the kernel cannot be compiled: %s", text.c_str ());
    else if (!*yo_lasterr ())
        yo_fail ("internal: the compiler failed without a reason");

    return failure ();
}

/* Return the bytes of LIST.  */
template <typename list_t>
ArrayRef<char>
bytesof (const list_t &list)
{
    return ArrayRef (reinterpret_cast<const char *> (list.data ()),
                     list.size () * sizeof *list.data ());
}

/* Put all parts of D, its object files FILES, and the signature of F into one
   block of memory.  */
yo_image_t *
assemble (yo_kern_t *f, draft_t &d, ArrayRef<yo_block_t> files)
{
    SmallVector<char, 0> code;
    SmallVector<uint64_t> ends;

    for (const yo_block_t &file : files)
    {
        auto *bytes = static_cast<const char *> (file.ptr);

        code.append (bytes, bytes + file.size);
        ends.push_back (code.size ());
    }

    static constexpr size_t widths[] = { sizeof (yo_arginfo_t),
                                         sizeof (yo_limit_t),
                                         sizeof (yo_derived_t),
                                         sizeof (yo_range_t),
                                         sizeof (yo_slot_t),
                                         sizeof (yo_cmd_t),
                                         sizeof (int64_t),
                                         1,
                                         1,
                                         sizeof (uint64_t) };

    const ArrayRef<char> parts[] = { bytesof (f->body->args),
                                     bytesof (f->body->limits),
                                     bytesof (d.derived),
                                     bytesof (d.ranges),
                                     bytesof (d.slots),
                                     bytesof (d.cmds),
                                     bytesof (d.words),
                                     d.data,
                                     code,
                                     bytesof (ends) };

    size_t size = llvm::alignTo (sizeof (yo_image_t), 8);
    yo_image_t head = {};

    static_assert (std::size (parts) == yo_numparts
                   && std::size (widths) == yo_numparts);

    for (int i = 0; i < yo_numparts; i++)
    {
        head.parts[i].count = parts[i].size () / widths[i];
        head.parts[i].at = size / 8;
        size += llvm::alignTo (parts[i].size (), 8);
    }

    auto *all = static_cast<char *> (calloc (1, size));

    if (!all || size > UINT32_MAX)
    {
        free (all);
        yo_fail ("there is no memory for the kernel");

        return nullptr;
    }

    strncpy (head.stamp, YO_STAMP, sizeof head.stamp - 1);
    head.size = size;
    head.target = f->c->dev->target.hash;
    head.tmp = d.tmp;
    head.ndyn = f->ndyn;
    head.nflags = d.nflags;
    head.nsteps = d.steps.size ();
    head.isopen = d.isopen;

    for (int i = 0; i < yo_numparts; i++)
        llvm::copy (parts[i], all + head.parts[i].at * 8);

    auto *image = reinterpret_cast<yo_image_t *> (all);

    *image = head;
    image->sum = yo_hash (&image->size, size - offsetof (yo_image_t, size));

    return image;
}

/* Compile MOD, which is the kernel F, or return null.  */
yo_image_t *
build (yo_kern_t *f, ModuleOp mod)
{
    yo_dev_t &dev = *f->c->dev;
    SmallVector<yo_block_t> files;
    draft_t d;

    if (failed (compile_new (mod, dev.target, d)))
        return nullptr;

    for (auto &object : d.objects)
    {
        /* A zero behind it, for drivers that read text.  */
        object.push_back (0);
        object.pop_back ();
        files.push_back ({ object.data (), object.size () });
    }

    if (!dev.ops->link || files.empty ())
        return assemble (f, d, files);

    /* A GPU needs a single file.  */
    yo_block_t linked = {};

    linked.ptr
        = dev.ops->link (&dev, files.size (), files.data (), &linked.size);

    yo_image_t *image = linked.ptr ? assemble (f, d, linked) : nullptr;

    free (linked.ptr);

    return image;
}

/* Find the program of F, which is closed, or make it.  */
yo_prog_t *
find_or_build (yo_kern_t *f)
{
    yo_ctx_t *c = f->c;
    uint64_t key[2];
    OwningOpRef<ModuleOp> mod = isolate (*f->body);

    set_key (key, *mod, c->dev->target);

    for (yo_prog_t *p = c->progs; p; p = p->next)
        if (p->key[0] == key[0] && p->key[1] == key[1])
        {
            p->refs++;

            return p;
        }

    yo_image_t *image = c->nocache ? nullptr : yo_diskload (c, key);
    bool ismapped = image;

    if (!image)
        image = build (f, *mod);

    if (!image)
        return nullptr;

    if (!ismapped && !c->nocache)
        yo_disksave (key, image);

    yo_prog_t *p = yo_prognew (c, image, ismapped);

    if (p)
        std::copy_n (key, 2, p->key);

    return p;
}

}

/* Return all dialects that the compiler uses, with their interfaces.  */
const DialectRegistry &
get_dialects ()
{
    static const DialectRegistry all = []
    {
        DialectRegistry r;

        r.insert<YoDialect, affine::AffineDialect, arith::ArithDialect,
                 bufferization::BufferizationDialect, func::FuncDialect,
                 linalg::LinalgDialect, math::MathDialect,
                 memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect,
                 ub::UBDialect, vector::VectorDialect, x86::X86Dialect> ();

        affine::registerValueBoundsOpInterfaceExternalModels (r);
        arith::registerBufferizableOpInterfaceExternalModels (r);
        arith::registerValueBoundsOpInterfaceExternalModels (r);
        linalg::registerAllDialectInterfaceImplementations (r);
        scf::registerBufferizableOpInterfaceExternalModels (r);
        scf::registerValueBoundsOpInterfaceExternalModels (r);
        tensor::registerBufferizableOpInterfaceExternalModels (r);
        tensor::registerInferTypeOpInterfaceExternalModels (r);
        tensor::registerSubsetOpInterfaceExternalModels (r);
        tensor::registerTilingInterfaceExternalModels (r);
        tensor::registerValueBoundsOpInterfaceExternalModels (r);
        vector::registerBufferizableOpInterfaceExternalModels (r);
        vector::registerSubsetOpInterfaceExternalModels (r);
        arith::registerConvertArithToLLVMInterface (r);
        cf::registerConvertControlFlowToLLVMInterface (r);
        registerConvertMemRefToLLVMInterface (r);
        ub::registerConvertUBToLLVMInterface (r);
        registerBuiltinDialectTranslation (r);
        registerLLVMDialectTranslation (r);

        return r;
    }();

    return all;
}

/* Return whether YO_DUMP asks for STAGE.  */
bool
should_dump (StringRef stage)
{
    const char *want = getenv ("YO_DUMP");

    return want
           && (StringRef (want) == "all" || StringRef (want).contains (stage));
}

/* Print OP if YO_DUMP asks for STAGE.  */
void
dump (Operation *op, StringRef stage)
{
    if (should_dump (stage))
        llvm::errs () << "// " << stage << '\n' << *op << '\n';
}

}

uint64_t
yo_hash (const void *bytes, size_t size)
{
    return llvm::xxh3_64bits (
        StringRef (static_cast<const char *> (bytes), size));
}

void
yo_prune (const char *folder)
{
    /* LLVM looks at most every 20 minutes.  The oldest files go first.  */
    llvm::CachePruningPolicy policy;

    policy.Expiration = std::chrono::seconds (0);
    policy.MaxSizePercentageOfAvailableSpace = 0;
    policy.MaxSizeBytes = uint64_t (512) << 20;

    if (auto done = llvm::pruneCache (folder, policy); !done)
        llvm::consumeError (done.takeError ());
}

int
yo_kasm (yo_kern_t *f, yo_writer_t write, void *user)
{
    if (!f || !f->body || !f->prog)
        return yo_fail ("only a kernel that was compiled here has assembly");

    OwningOpRef<ModuleOp> mod = yo::isolate (*f->body);
    yo::draft_t d;

    d.istext = true;

    if (failed (yo::compile_new (*mod, f->c->dev->target, d)))
        return -1;

    for (auto &text : d.objects)
        if (write (user, text.data (), text.size ()))
            return yo_fail ("the text could not be written");

    return 0;
}

int
yo_compile (yo_kern_t *f)
{
    if (!f || (f->body && !f->body->iskernel))
        return yo_fail ("only a kernel can be compiled");

    if (f->prog)
        return 0;

    if (yo_kclose (f))
        return -1;

    f->prog = yo::find_or_build (f);

    if (f->prog)
        return 0;

    if (*f->name)
        yo_fail ("%s: %s", f->name, yo_lasterr ());

    return -1;
}
