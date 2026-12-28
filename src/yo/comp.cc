/* comp.cc - Runs the stages of the compiler.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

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
#include <map>

using namespace mlir;

namespace yo
{

namespace
{

/* Return a module with only the kernel K.  Its name and the numbers of its
   axes do not depend on what else is in the context.  */
OwningOpRef<ModuleOp>
isolate (yo_body_t &k)
{
    OwningOpRef<ModuleOp> mod = ModuleOp::create (UnknownLoc::get (&k.ir.mlir));
    Operation *copy = k.func->clone ();

    mod->push_back (copy);
    SymbolTable::setSymbolName (copy, "k0");

    /* The order of axes stays, as it is the order of loops.  */
    std::map<uint64_t, uint64_t> numbers;

    copy->walk ([&] (AxisOp axis) { numbers[axis.getId ()] = 0; });

    uint64_t count = 0;

    for (auto &entry : numbers)
        entry.second = count++;

    copy->walk ([&] (AxisOp axis) { axis.setId (numbers[axis.getId ()]); });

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

/* Runs a stage as a pass of MLIR.  */
template <typename op_t>
class stage_pass : public PassWrapper<stage_pass<op_t>, OperationPass<op_t>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID (stage_pass)

    using run_fn = LogicalResult (op_t, const yo_target_t &);

    stage_pass (run_fn *run, const yo_target_t &target)
        : run (run), target (target)
    {
    }

    void
    runOnOperation () final
    {
        if (failed (run (this->getOperation (), target)))
            this->signalPassFailure ();
    }

  private:
    run_fn *run;
    const yo_target_t &target;
};

template <typename op_t>
std::unique_ptr<Pass>
create_stage (LogicalResult (*run) (op_t, const yo_target_t &),
              const yo_target_t &target)
{
    return std::make_unique<stage_pass<op_t>> (run, target);
}

/* Run the passes that ADD adds.  */
LogicalResult
run_passes (ModuleOp mod, const char *stage,
            llvm::function_ref<void (OpPassManager &)> add)
{
    PassManager pm (mod.getContext ());
    pm.enableVerifier (yo_flag ("YO_VERIFY"));
    add (pm);

    LogicalResult done = pm.run (mod);

    dump (mod, stage);

    return done;
}

void
add_cleanup (OpPassManager &pm)
{
    pm.addPass (createCanonicalizerPass ());
    pm.addPass (createCSEPass ());
}

/* Threads for the passes of MLIR, which run on several steps at once.
   They only exist while a kernel is compiled.  */
class pass_threads
{
  public:
    pass_threads (MLIRContext &c, unsigned count)
        : c (c), pool (llvm::hardware_concurrency (count))
    {
        c.setThreadPool (pool);
    }

    ~pass_threads ()
    {
        c.disableMultithreading ();
    }

  private:
    MLIRContext &c;
    llvm::DefaultThreadPool pool;
};

/* Compile MOD to P.  */
LogicalResult
compile (ModuleOp mod, const yo_target_t &target, draft &d)
{
    dump (mod, "yo");
    mod.getContext ()->loadAllAvailableDialects ();

    auto stage = [&] (auto *run)
    {
        return create_stage (run, target);
    };

    auto high = [&] (OpPassManager &pm)
    {
        add_cleanup (pm);
        pm.addPass (stage (check_types));
        pm.addPass (stage (lower_to_linalg));
        add_cleanup (pm);
        OpPassManager &f = pm.nest<func::FuncOp> ();

        f.addPass (stage (fuse_loops));

        if (!target.isgpu)
            f.addPass (stage (count_bits));

        f.addPass (stage (pack_operands));
        f.addPass (stage (split_sums));

        if (!target.isgpu)
            f.addPass (stage (widen_sums));

        add_cleanup (pm);
    };

    auto steps = [&] (OpPassManager &pm)
    {
        pm.addPass (stage (cut_steps));
        pm.addPass (stage (bufferize_kernels));
        pm.addPass (createCSEPass ());
        pm.addNestedPass<func::FuncOp> (
            stage (target.isgpu ? distribute_items : tile_loops));
    };

    auto low = [&] (OpPassManager &pm)
    {
        OpPassManager &f = pm.nest<func::FuncOp> ();

        add_cleanup (f);
        f.addPass (stage (vectorize_loops));
        add_cleanup (f);
        f.addPass (stage (bufferize_steps));
        add_cleanup (f);
        f.addPass (stage (flatten_loops));
        add_cleanup (f);
        f.addPass (stage (lower_math));
        f.addPass (createLoopInvariantCodeMotionPass ());

        if (!target.isgpu)
            f.addPass (stage (prefetch_rows));

        f.addPass (stage (pack_bits));

        if (!target.isgpu)
            f.addPass (stage (pair_products));

        f.addPass (stage (split_vectors));
    };

    if (failed (run_passes (mod, "linalg", high))
        || failed (run_passes (mod, "step", steps)))
        return failure ();

    for (auto func : llvm::to_vector (mod.getOps<func::FuncOp> ()))
    {
        if (func->hasAttr (mark::step))
            continue;

        if (failed (write_commands (func, target, d)))
            return failure ();

        func.erase ();
    }

    for (auto data : llvm::to_vector (mod.getOps<memref::GlobalOp> ()))
        data.erase ();

    if (d.steps.empty ())
        return success ();

    constexpr size_t least_steps = 2;
    std::optional<pass_threads> threads;
    unsigned count = target.isgpu ? yo_numcores () : target.cores;

    if (d.steps.size () >= least_steps && count > 1)
        threads.emplace (*mod.getContext (), count);

    if (failed (run_passes (mod, "loop", low)))
        return failure ();

    return emit_objects (mod, target, d);
}

/* Compile MOD, and report problems as the last error.  */
LogicalResult
compile_new (ModuleOp mod, const yo_target_t &target, draft &d)
{
    std::string text;

    ScopedDiagnosticHandler handler (mod.getContext (),
                                     [&] (Diagnostic &problem)
                                     {
                                         if (problem.getSeverity ()
                                                 == DiagnosticSeverity::Error
                                             && text.empty ())
                                             text = problem.str ();

                                         return success ();
                                     });

    yo_fail ("%s", "");

    if (succeeded (compile (mod, target, d)))
        return success ();

    if (!text.empty ())
        yo_fail ("the kernel cannot be compiled: %s", text.c_str ());
    else if (!*yo_error ())
        yo_fail ("internal: the compiler failed without a reason");

    return failure ();
}

/* Put all parts of D and the signature of F into one block of memory.  */
const yo_image_t *
assemble (yo_fn_t *f, draft &d, ArrayRef<yo_block_t> files)
{
    yo_image_t head = {};
    SmallVector<uint64_t> ends;

    for (const yo_block_t &file : files)
        ends.push_back ((ends.empty () ? 0 : ends.back ()) + file.size);

    auto bytes = [] (const auto &list)
    {
        return ArrayRef (reinterpret_cast<const char *> (list.data ()),
                         list.size () * sizeof (*list.data ()));
    };

    ArrayRef args (f->args, f->nargs);
    const std::pair<size_t, ArrayRef<char>> parts[]
        = { { args.size (), bytes (args) },
            { f->body->limits.size (), bytes (f->body->limits) },
            { d.derived.size (), bytes (d.derived) },
            { d.ranges.size (), bytes (d.ranges) },
            { d.slots.size (), bytes (d.slots) },
            { d.cmds.size (), bytes (d.cmds) },
            { d.words.size (), bytes (d.words) },
            { d.data.size (), bytes (d.data) },
            { ends.empty () ? 0 : ends.back (), {} },
            { ends.size (), bytes (ends) } };

    static_assert (std::size (parts) == yo_numparts);

    size_t size = llvm::alignTo (sizeof head, 8);

    for (auto [i, part] : llvm::enumerate (parts))
    {
        head.parts[i].count = uint32_t (part.first);
        head.parts[i].at = uint32_t (size / 8);
        size += llvm::alignTo (
            i == yo_partcode ? part.first : part.second.size (), 8);
    }

    auto *image = static_cast<char *> (calloc (1, size));

    if (!image || size > UINT32_MAX)
        return free (image), yo_fail ("there is no memory for the kernel"),
               nullptr;

    strncpy (head.stamp, YO_STAMP, sizeof head.stamp - 1);
    head.size = size;
    head.target = f->c->dev->target.hash;
    head.tmp = d.tmp;
    head.ndyn = f->ndyn;
    head.nflags = d.nflags;
    head.nsteps = uint32_t (d.steps.size ());
    head.isopen = d.isopen;

    for (auto [i, part] : llvm::enumerate (parts))
        llvm::copy (part.second, image + size_t (head.parts[i].at) * 8);

    char *code = image + size_t (head.parts[yo_partcode].at) * 8;

    for (const yo_block_t &file : files)
        code = std::copy_n (static_cast<const char *> (file.ptr), file.size,
                            code);

    memcpy (image, &head, sizeof head);
    constexpr size_t begin = offsetof (yo_image_t, size);

    head.sum = yo_hash (image + begin, size - begin);
    memcpy (image, &head, sizeof head);

    return reinterpret_cast<const yo_image_t *> (image);
}

/* Compile MOD, which is the kernel F, or return null.  */
const yo_image_t *
build (yo_fn_t *f, ModuleOp mod)
{
    const yo_dev_t &dev = *f->c->dev;
    draft d;

    if (failed (compile_new (mod, dev.target, d)))
        return nullptr;

    SmallVector<yo_block_t> files;

    for (auto &object : d.objects)
        files.push_back ({ object.data (), object.size () });

    if (!dev.target.isgpu || files.empty ())
        return assemble (f, d, files);

    /* A GPU needs a single file.  */
    size_t size = 0;
    char *linked = yo_link (dev.info.chip, unsigned (files.size ()),
                            files.data (), &size);

    if (!linked)
        return nullptr;

    const yo_image_t *image = assemble (f, d, yo_block_t{ linked, size });

    free (linked);

    return image;
}

/* Find the program of F, which is closed, or make it.  */
yo_prog_t *
find_or_build (yo_fn_t *f)
{
    yo_ctx_t *c = f->c;
    uint64_t key[2];
    OwningOpRef<ModuleOp> mod = isolate (*f->body);

    set_key (key, *mod, c->dev->target);

    for (yo_prog_t *p = c->progs; p; p = p->next)
    {
        if (p->key[0] == key[0] && p->key[1] == key[1])
            return ++p->refs, p;
    }

    const yo_image_t *image = c->nocache ? nullptr : yo_diskload (c, key);
    bool ismapped = image;

    if (!image && !(image = build (f, *mod)))
        return nullptr;

    if (!ismapped && !c->nocache)
        yo_disksave (key, image);

    yo_prog_t *p = yo_proginit (c, image, ismapped);

    if (p)
        std::copy_n (key, 2, p->key);

    return p;
}

}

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

bool
should_dump (StringRef stage)
{
    const char *want = getenv ("YO_DUMP");

    return want
           && (StringRef (want) == "all" || StringRef (want).contains (stage));
}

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
yo_compile (yo_fn_t *f)
{
    if (!f || (f->body && !f->body->iskernel))
        return yo_fail ("only a kernel can be compiled");

    if (f->prog)
        return 0;

    if (yo_fnclose (f))
        return -1;

    f->prog = yo::find_or_build (f);

    if (f->prog)
        return 0;

    std::string text = yo_error ();

    return f->name ? yo_fail ("%s: %s", f->name, text.c_str ()) : -1;
}
