/* run.c - Kernels, their programs, and launches.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "core.h"
#include "stamp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/* Functions.  */

yo_kern_t *
yo_knew (yo_ctx_t *c, const char *name)
{
    size_t size = name ? strlen (name) : 0;
    yo_kern_t *f = calloc (1, sizeof *f + size + 1);

    if (!f)
        return yo_none ("there is no memory for a function");

    if (size)
        memcpy (f->name, name, size);

    f->c = c;
    f->next = c->kerns;

    if (f->next)
        f->next->prev = f;

    return c->kerns = f;
}

void
yo_kfree (yo_kern_t *f)
{
    if (!f)
        return;

    if (f->body)
        yo_bodyfree (f);

    if (f->prog)
        yo_progfree (f->c, f->prog);

    *(f->prev ? &f->prev->next : &f->c->kerns) = f->next;

    if (f->next)
        f->next->prev = f->prev;

    free (f->bufs);
    free (f);
}

yo_ctx_t *
yo_kctx (const yo_kern_t *f)
{
    return f->c;
}

const char *
yo_kname (const yo_kern_t *f)
{
    return f->name;
}

int
yo_kargs (const yo_kern_t *f)
{
    return f->nargs;
}

/* Return an argument.  One that does not exist has no type and rank -1.  */
static const yo_arginfo_t *
findarg (const yo_kern_t *f, int arg)
{
    static const yo_arginfo_t none = { .rank = -1 };

    return arg >= 0 && arg < f->nargs ? &f->args[arg] : &none;
}

yo_type_t
yo_argtype (const yo_kern_t *f, int arg)
{
    return findarg (f, arg)->type;
}

int
yo_argrank (const yo_kern_t *f, int arg)
{
    return findarg (f, arg)->rank;
}

int64_t
yo_argdim (const yo_kern_t *f, int arg, int i)
{
    const yo_arginfo_t *a = findarg (f, arg);

    return i >= 0 && i < a->rank ? a->dims[i] : -1;
}

int
yo_argisout (const yo_kern_t *f, int arg)
{
    return findarg (f, arg)->isout;
}

unsigned
yo_ksteps (const yo_kern_t *f)
{
    const yo_image_t *image = f->prog ? f->prog->image : NULL;
    unsigned count = 0;

    if (!image)
        return 0;

    const yo_cmd_t *cmds = yo_get (image, yo_partcmds);

    for (uint32_t i = 0; i < yo_numof (image, yo_partcmds); i++)
        count += cmds[i].kind == yo_cmdstep;

    return count;
}

size_t
yo_ktmp (const yo_kern_t *f)
{
    return f->bufs ? f->tmp : f->prog ? f->prog->image->tmp : 0;
}

/* Programs.  */

const void *
yo_get (const yo_image_t *image, yo_part_t part)
{
    const uint64_t *words = (const void *)image;

    return words + image->parts[part].at;
}

const yo_image_t *
yo_check (yo_ctx_t *c, const void *bytes, size_t size)
{
    const yo_image_t *image = bytes;

    if (size < sizeof *image
        || strncmp (image->stamp, YO_STAMP, sizeof image->stamp))
        return yo_none ("this is not a kernel that this version of Yo saved");

    if (image->size != size
        || image->sum
               != yo_hash (&image->size, size - offsetof (yo_image_t, size)))
        return yo_none ("the saved kernel is damaged");

    if (image->target != c->dev->target.hash)
        return yo_none ("the kernel was saved for another kind of device");

    return image;
}

/* Free IMAGE, which is a file in memory if ISMAPPED.  */
static void
freeimage (yo_image_t *image, bool ismapped)
{
    if (ismapped)
        munmap (image, image->size);
    else
        free (image);
}

yo_prog_t *
yo_prognew (yo_ctx_t *c, yo_image_t *image, bool ismapped)
{
    const yo_devops_t *ops = c->dev->ops;
    size_t size = yo_numof (image, yo_partdata);
    yo_prog_t *p = malloc (sizeof *p);

    if (!p)
    {
        freeimage (image, ismapped);

        return yo_none ("there is no memory for a kernel");
    }

    *p = (yo_prog_t){
        .image = image, .ismapped = ismapped, .refs = 1, .next = c->progs
    };

    c->progs = p;

    if (image->nsteps)
        p->code = ops->newcode (c->dev, image);

    if (size)
        p->data = yo_devnew (c->dev, size);

    if (size && !p->data)
        yo_fail ("there is no memory for the constants of a kernel");

    if ((image->nsteps && !p->code) || (size && !p->data)
        || (size
            && ops->write (c->dev, p->data, yo_get (image, yo_partdata), size)))
    {
        yo_progfree (c, p);

        return NULL;
    }

    return p;
}

void
yo_progfree (yo_ctx_t *c, yo_prog_t *p)
{
    if (--p->refs)
        return;

    yo_prog_t **at = &c->progs;

    while (*at != p)
        at = &(*at)->next;

    *at = p->next;

    if (p->code)
        c->dev->ops->freecode (c->dev, p->code);

    yo_devfree (c->dev, p->data, yo_numof (p->image, yo_partdata));

    freeimage (p->image, p->ismapped);
    free (p);
}

int
yo_ksave (yo_kern_t *f, yo_writer_t write, void *user)
{
    if (yo_compile (f))
        return -1;

    const yo_image_t *image = f->prog->image;

    if (write (user, image, image->size))
        return yo_fail ("the kernel could not be written");

    return 0;
}

yo_kern_t *
yo_kload (yo_ctx_t *c, const void *bytes, size_t size)
{
    if (!bytes || !size)
        return yo_none ("a kernel needs bytes to load");

    /* The bytes may have any alignment, and go away.  */
    yo_image_t *image = malloc (size);

    if (!image)
        return yo_none ("there is no memory for a kernel");

    memcpy (image, bytes, size);

    if (!yo_check (c, image, size))
    {
        free (image);

        return NULL;
    }

    yo_prog_t *p = yo_prognew (c, image, false);

    if (!p)
        return NULL;

    yo_kern_t *f = yo_knew (c, NULL);

    if (!f)
    {
        yo_progfree (c, p);

        return NULL;
    }

    f->prog = p;
    f->args = yo_get (image, yo_partargs);
    f->nargs = yo_numof (image, yo_partargs);
    f->ndyn = image->ndyn;

    return f;
}

/* Lengths and memory.  */

/* Put R into the smallest gap between the N ranges PLACED that are in use at
   the same time.  These are sorted by their place, and R becomes one of
   them.  */
static void
placeone (yo_range_t **placed, uint32_t n, yo_range_t *r)
{
    uint64_t best = UINT64_MAX, end = 0;

    for (uint32_t i = 0; i < n; i++)
    {
        const yo_range_t *o = placed[i];

        if (o->last < r->first || o->first > r->last)
            continue;

        if (o->at >= end + r->size && o->at - end < best)
        {
            best = o->at - end;
            r->at = end;
        }

        if (o->at + o->size > end)
            end = o->at + o->size;
    }

    if (best == UINT64_MAX)
        r->at = end;

    for (; n && placed[n - 1]->at >= r->at; n--)
        placed[n] = placed[n - 1];

    placed[n] = r;
}

uint64_t
yo_place (yo_range_t *ranges, uint32_t count)
{
    /* Large ranges come first, as small ones fit into the gaps.  */
    yo_range_t **order = malloc ((2 * count + 1) * sizeof *order);
    yo_range_t **placed = order + count;
    uint64_t all = 0;
    uint32_t n = 0;

    if (!order)
        return UINT64_MAX;

    for (uint32_t i = 0; i < count; i++)
    {
        uint32_t to = n;

        if (ranges[i].first == UINT32_MAX || !ranges[i].size)
            continue;

        for (; to && order[to - 1]->size < ranges[i].size; to--)
            order[to] = order[to - 1];

        order[to] = &ranges[i];
        n++;

        if (ranges[i].size >= yo_large)
            ranges[i].size += yo_apart;
    }

    for (uint32_t i = 0; i < n; i++)
    {
        yo_range_t *r = order[i];

        placeone (placed, i, r);

        if (r->at + r->size > all)
            all = r->at + r->size;
    }

    free (order);

    return all;
}

/* Return N times the COUNT lengths at WORDS.  */
static uint64_t
product (uint64_t n, const int64_t *restrict words, uint32_t count,
         const int64_t *restrict known)
{
    for (uint32_t i = 0; i < count; i++)
        n *= yo_actual (words[i], known);

    return n;
}

/* Finish the step C, whose lists begin at WORDS, for the lengths KNOWN.  */
static void
resolvestep (yo_cmd_t *c, int64_t *restrict words,
             const int64_t *restrict known, bool isgpu)
{
    int64_t *nums = words + c->nslots, *list = nums + 2 * c->nnums;
    int64_t together = 1;

    for (uint32_t i = 0; i < c->nwork; i += 2 + list[i + 1])
    {
        double more = list[i] / 32.0;

        for (int64_t j = 0; j < list[i + 1]; j++)
            more *= yo_actual (list[i + 2 + j], known);

        c->work += more < 1e15 ? more + 1 : 1e15;
    }

    list += c->nwork;

    for (uint32_t i = 0; i < c->nunits; i++, list += 2)
        c->size *= (yo_actual (list[0], known) + list[1] - 1) / list[1];

    /* The compiler made the smallest units that are possible.  As many as with
       known lengths are enough.  */
    if (c->nunits && !isgpu)
    {
        int64_t want = c->work / 500;

        want = want > c->most ? c->most : want;
        want = want < 1 ? 1 : want;
        together = (c->size + want - 1) / want;
        together = together < 1 ? 1 : together;
        c->size = (c->size + together - 1) / together;
    }

    for (uint32_t i = 0; i < c->nnums; i++, nums += 2)
        if (nums[0] == yo_numlen)
            nums[1] = yo_actual (nums[1], known);
        else if (nums[0] == yo_numunits)
            nums[1] = isgpu ? c->size : together;
}

/* Return a copy of a part of the image at *AT, and move *AT behind it.  */
static void *
copypart (char **restrict at, const yo_image_t *restrict image, yo_part_t part,
          size_t size)
{
    void *to = *at;

    size *= yo_numof (image, part);
    memcpy (to, yo_get (image, part), size);
    *at += size;

    return to;
}

/* Return the bytes of all lists that a launch with dynamic lengths changes.  */
static size_t
opensize (const yo_image_t *image)
{
    return yo_numof (image, yo_partcmds) * sizeof (yo_cmd_t)
           + yo_numof (image, yo_partslots) * sizeof (yo_slot_t)
           + yo_numof (image, yo_partwords) * sizeof (int64_t)
           + yo_numof (image, yo_partranges) * sizeof (yo_range_t);
}

/* Make the commands of F for the lengths in F->known, in the memory AT.  */
static int
resolve (yo_kern_t *f, char *at)
{
    const yo_image_t *image = f->prog->image;
    const yo_derived_t *derived = yo_get (image, yo_partderived);
    yo_cmd_t *cmds = copypart (&at, image, yo_partcmds, sizeof *cmds);
    yo_slot_t *slots = copypart (&at, image, yo_partslots, sizeof *slots);
    int64_t *words = copypart (&at, image, yo_partwords, sizeof *words);
    yo_range_t *ranges = copypart (&at, image, yo_partranges, sizeof *ranges);
    uint32_t nranges = yo_numof (image, yo_partranges);
    int64_t *known = f->known;

    for (uint32_t i = 0; i < yo_numof (image, yo_partderived); i++)
    {
        const yo_derived_t *d = &derived[i];
        int64_t n = yo_actual (d->n, known);

        known[f->ndyn + i] = n / d->divisor * d->factor + n * d->keep;
    }

    for (uint32_t i = 0; i < nranges; i++)
    {
        yo_range_t *r = &ranges[i];

        if (!r->nlens)
            continue;

        r->size = product (r->size, words + r->words, r->nlens, known);
        r->size = yo_roundup ((r->size + 7) / 8, yo_align);
    }

    f->tmp = yo_place (ranges, nranges);

    if (f->tmp == UINT64_MAX)
        return yo_fail ("there is no memory for a launch");

    for (uint32_t i = 0; i < yo_numof (image, yo_partslots); i++)
        if (slots[i].origin == yo_fromarena)
            slots[i].value = ranges[slots[i].value].at;

    for (uint32_t i = 0; i < yo_numof (image, yo_partcmds); i++)
    {
        yo_cmd_t *c = &cmds[i];

        if (c->kind == yo_cmdstep)
            resolvestep (c, words + c->words, known, f->c->dev->target.isgpu);
        else if (c->nlens)
            c->size = (product (c->size, words + c->words, c->nlens, known) + 7)
                      / 8;
    }

    f->cmds = cmds;
    f->slots = slots;
    f->words = words;

    return 0;
}

/* Allocate what the launches of F need.  */
static int
reserve (yo_kern_t *f)
{
    const yo_image_t *image = f->prog->image;
    size_t nslots = yo_numof (image, yo_partslots);
    size_t nknown = f->ndyn + yo_numof (image, yo_partderived);
    size_t open = image->isopen ? opensize (image) : 0;

    f->bufs = calloc (1, (f->nargs + nslots + nknown + 1) * 8 + open);

    if (!f->bufs)
        return yo_fail ("there is no memory for a launch");

    void *next = f->bufs + f->nargs;

    f->ptrs = next;
    next = f->ptrs + nslots;
    f->known = next;
    f->tmp = image->tmp;
    f->cmds = yo_get (image, yo_partcmds);
    f->slots = yo_get (image, yo_partslots);
    f->words = yo_get (image, yo_partwords);

    return 0;
}

/* Launches.  */

/* Find the dynamic lengths KNOWN in the shape of argument I, or check those
   that are known already.  */
static int
matchshape (const yo_arginfo_t *arg, int i, const yo_buf_t *b,
            int64_t *restrict known)
{
    bool same = b->rank == arg->rank;

    for (int j = 0; j < arg->rank && same; j++)
    {
        int64_t want = arg->dims[j], have = b->dims[j];

        if (!yo_isdyn (want))
        {
            same = have == want;
            continue;
        }

        int64_t *n = &known[yo_dynindex (want)], now = have - yo_dynrest (want);

        if (now <= 0)
            return yo_fail ("a dimension of buffer %d is too short", i);

        if (*n && *n != now)
            return yo_fail ("buffer %d does not fit to the others: its "
                            "dimension of length %" PRId64
                            " should have %" PRId64,
                            i, have, yo_actual (want, known));

        *n = now;
    }

    if (!same)
        return yo_fail ("buffer %d has another shape than the argument", i);

    return 0;
}

/* Check that nothing the kernel stores into is also another argument.  */
static int
checkoverlap (const yo_kern_t *f, yo_buf_t *const *args)
{
    for (int out = 0; out < f->nargs; out++)
    {
        const yo_buf_t *b = args[out];

        for (int i = 0; i < f->nargs && f->args[out].isout; i++)
        {
            const yo_buf_t *a = args[i];

            if (i != out && a->ptr < b->ptr + b->size
                && b->ptr < a->ptr + a->size)
                return yo_fail ("the kernel stores into buffer %d, which "
                                "shares memory with buffer %d",
                                out, i);
        }
    }

    return 0;
}

/* Check that the buffers ARGS fit to F, and find the dynamic lengths.  */
static int
checkargs (const yo_kern_t *f, int count, yo_buf_t *const *args,
           int64_t *restrict known)
{
    const yo_image_t *image = f->prog->image;
    const yo_limit_t *limits = yo_get (image, yo_partlimits);

    if (count != f->nargs)
        return yo_fail ("the kernel has %d arguments, but got %d buffers",
                        f->nargs, count);

    for (int i = 0; i < count; i++)
    {
        const yo_buf_t *b = args[i];

        if (!b)
            return yo_fail ("buffer %d is null", i);

        if (b->c != f->c)
            return yo_fail ("buffer %d belongs to another context", i);

        if (b->type != f->args[i].type)
            return yo_fail ("buffer %d has another type than the argument", i);

        if (matchshape (&f->args[i], i, b, known))
            return -1;
    }

    for (uint32_t i = 0; i < yo_numof (image, yo_partlimits); i++)
    {
        int64_t last = yo_actual (limits[i].last, known);
        int64_t size = yo_actual (limits[i].size, known);

        if (last >= size)
            return yo_fail ("the kernel reaches position %" PRId64
                            " of a dimension of length %" PRId64,
                            last, size);
    }

    return checkoverlap (f, args);
}

/* Make sure that the arena has SIZE bytes.  */
static int
growarena (yo_ctx_t *c, size_t size)
{
    if (size <= c->arenasize)
        return 0;

    /* Launches that use the old one still finish.  */
    yo_devfree (c->dev, c->arena, c->arenasize);
    c->epoch++;
    c->arena = yo_devnew (c->dev, size);
    c->arenasize = c->arena ? size : 0;

    if (!c->arena)
        return yo_fail ("there is no memory for %zu bytes of temporary values",
                        size);

    return 0;
}

/* Check the buffers ARGS, and find the memory of the slots for them.  */
static int
prepare (yo_kern_t *f, int count, yo_buf_t *const *args)
{
    const yo_image_t *image = f->prog->image;
    size_t nslots = yo_numof (image, yo_partslots);
    size_t lengths = f->ndyn * sizeof (int64_t);
    int64_t known[f->ndyn + 1];

    memset (known, 0, sizeof known);
    f->epoch = 0;

    if (checkargs (f, count, args, known) || (!f->bufs && reserve (f)))
        return -1;

    /* No length is 0, so this also is true for the first launch.  */
    if (image->isopen && memcmp (known, f->known, lengths))
    {
        void *lists = f->known + f->ndyn + yo_numof (image, yo_partderived);

        memcpy (f->known, known, lengths);

        if (resolve (f, lists))
        {
            f->known[0] = 0;

            return -1;
        }
    }

    if (growarena (f->c, f->tmp))
        return -1;

    for (size_t i = 0; i < nslots; i++)
    {
        yo_slot_t slot = f->slots[i];

        f->ptrs[i] = slot.origin == yo_fromarg     ? args[slot.value]->ptr
                     : slot.origin == yo_fromarena ? f->c->arena + slot.value
                                                   : f->prog->data + slot.value;
    }

    for (int i = 0; i < count; i++)
        f->bufs[i] = args[i];

    f->epoch = f->c->epoch;

    return 0;
}

/* Copy from FROM to TO, or only the pieces.  */
static int
copy (yo_dev_t *d, const yo_cmd_t *c, const int64_t *words, const char *from,
      char *to)
{
    if (from == to)
        return 0;

    if (!c->npieces)
        return d->ops->copy (d, to, from, c->size);

    for (uint32_t i = 0; i < c->npieces; i++, words += 4)
        for (int64_t j = 0; j < words[3]; j++)
        {
            int64_t at = words[0] + j * words[2];

            if (d->ops->copy (d, to + at, from + at, words[1]))
                return -1;
        }

    return 0;
}

/* A loop that runs: where it begins, and its iteration.  */
struct loop
{
    uint32_t begin;
    int64_t i;
};

typedef struct loop loop_t;

/* Run the step C alone, and print how long it takes.  */
static yo_cold int
timestep (yo_kern_t *f, const yo_cmd_t *c, yo_word_t *args)
{
    yo_dev_t *d = f->c->dev;
    struct timespec from, to;

    if (d->ops->sync (d))
        return -1;

    clock_gettime (CLOCK_MONOTONIC, &from);

    if (d->ops->run (d, f->prog->code, c, args) || d->ops->sync (d))
        return -1;

    clock_gettime (CLOCK_MONOTONIC, &to);

    double ms
        = (to.tv_sec - from.tv_sec) * 1e3 + (to.tv_nsec - from.tv_nsec) * 1e-6;

    fprintf (stderr, "yo: %s, step %u: %.3f ms for %lld units\n",
             *f->name ? f->name : "kernel", c->a, ms, (long long)c->size);

    return 0;
}

/* Run the step C.  */
static int
runstep (yo_kern_t *f, const yo_cmd_t *c, void *const *ptrs,
         const loop_t *loops)
{
    const int64_t *words = f->words + c->words;
    yo_word_t args[c->nslots + c->nnums + 1], *arg = args;

    for (uint32_t i = 0; i < c->nslots; i++)
        (arg++)->ptr = ptrs[*words++];

    for (uint32_t i = 0; i < c->nnums; i++, words += 2)
        (arg++)->num = words[0] == yo_numloop ? loops[words[1]].i : words[1];

    yo_dev_t *d = f->c->dev;

    return f->c->istimed ? timestep (f, c, args)
                         : d->ops->run (d, f->prog->code, c, args);
}

/* Run all commands.  */
static int
launch (yo_kern_t *f)
{
    const yo_image_t *image = f->prog->image;
    uint32_t ncmds = yo_numof (image, yo_partcmds);
    uint32_t nslots = yo_numof (image, yo_partslots);
    yo_dev_t *d = f->c->dev;
    bool flags[image->nflags + 1];
    void *ptrs[nslots + 1];
    loop_t loops[yo_maxdepth + 1], *loop = loops;

    for (uint32_t i = 0; i < nslots; i++)
        ptrs[i] = f->ptrs[i];

    for (uint32_t at = 0; at < ncmds; at++)
    {
        const yo_cmd_t *c = &f->cmds[at];

        switch (c->kind)
        {
        case yo_cmdstep:
            if (runstep (f, c, ptrs, loops + 1))
                return -1;

            break;

        case yo_cmdcopy:
            if (copy (d, c, f->words + c->words + c->nlens, ptrs[c->a],
                      ptrs[c->b]))
                return -1;

            break;

        case yo_cmdloop:
            if (c->size && (c->a == yo_noflag || flags[c->a]))
                *++loop = (loop_t){ at, 0 };
            else
                at += c->b + 1;

            break;

        case yo_cmdend:
            if (++loop->i < f->cmds[loop->begin].size
                && (c->a == yo_noflag || flags[c->a]))
                at = loop->begin;
            else
                loop--;

            break;

        case yo_cmdswap:
        {
            void *old = ptrs[c->a];

            ptrs[c->a] = ptrs[c->b];
            ptrs[c->b] = old;
            break;
        }

        case yo_cmdtest:
        {
            uint8_t byte = 0;

            if (d->ops->read (d, &byte, ptrs[c->a], 1))
                return -1;

            flags[c->b] = byte & 1;
            break;
        }

        case yo_cmdif:
            at += flags[c->a] ? 0 : c->size;
            break;

        case yo_cmdelse:
            at += c->size;
            break;
        }
    }

    return 0;
}

int
yo_launchv (yo_kern_t *f, int count, yo_buf_t *const *args)
{
    if ((!f || !f->prog) && yo_compile (f))
        return -1;

    /* Most launches have the buffers of the one before.  */
    bool again = f->epoch == f->c->epoch && count == f->nargs;

    for (int i = 0; i < count && again; i++)
        again = args[i] == f->bufs[i];

    if (!again && prepare (f, count, args))
        return -1;

    return launch (f);
}
