/* run.c - Launches, and what is known about compiled kernels.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "core.h"
#include "stamp.h"
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* Functions.  */

yo_fn_t *
yo_fnnew (yo_ctx_t *c, const char *name)
{
    yo_fn_t *f = calloc (1, sizeof *f);

    if (!f || (name && !(f->name = strdup (name))))
    {
        free (f);

        return yo_fail ("there is no memory for a function"), NULL;
    }

    f->c = c;
    f->next = c->fns;

    if (f->next)
        f->next->prev = f;

    return c->fns = f;
}

void
yo_fnfree (yo_fn_t *f)
{
    if (!f)
        return;

    if (f->body)
    {
        yo_bodyfree (f);
        free (f->args);
    }

    if (f->prog)
        yo_progfree (f->c, f->prog);

    *(f->prev ? &f->prev->next : &f->c->fns) = f->next;

    if (f->next)
        f->next->prev = f->prev;

    free (f->bufs);
    free (f->name);
    free (f);
}

yo_ctx_t *
yo_fnctx (yo_fn_t *f)
{
    return f->c;
}

const char *
yo_fnname (yo_fn_t *f)
{
    return f->name ? f->name : "";
}

int
yo_fnargs (yo_fn_t *f)
{
    return (int)f->nargs;
}

static bool
hasarg (yo_fn_t *f, int arg)
{
    return arg >= 0 && (uint32_t)arg < f->nargs;
}

yo_type_t
yo_argtype (yo_fn_t *f, int arg)
{
    return hasarg (f, arg) ? f->args[arg].type : 0;
}

int
yo_argrank (yo_fn_t *f, int arg)
{
    return hasarg (f, arg) ? f->args[arg].rank : -1;
}

int64_t
yo_argdim (yo_fn_t *f, int arg, int i)
{
    return i >= 0 && i < yo_argrank (f, arg) ? f->args[arg].dims[i] : -1;
}

int
yo_argisout (yo_fn_t *f, int arg)
{
    return hasarg (f, arg) && f->args[arg].isout;
}

unsigned
yo_fnsteps (yo_fn_t *f)
{
    return f->prog ? f->prog->image->nsteps : 0;
}

size_t
yo_fntmp (yo_fn_t *f)
{
    return f->bufs ? f->plan.tmp : f->prog ? f->prog->image->tmp : 0;
}

/* Programs.  */

const yo_image_t *
yo_check (yo_ctx_t *c, const void *bytes, size_t size)
{
    const yo_image_t *image = bytes;
    size_t head = offsetof (yo_image_t, size);

    if (size < sizeof *image || strncmp (image->stamp, YO_STAMP, 40))
        return yo_fail ("this is not a kernel that this version of Yo saved"),
               NULL;

    if (image->size != size
        || image->sum != yo_hash ((const char *)bytes + head, size - head))
        return yo_fail ("the saved kernel is damaged"), NULL;

    if (image->target != c->dev->target.hash)
        return yo_fail ("the kernel was saved for another kind of device"),
               NULL;

    return image;
}

static void
imagefree (const yo_image_t *image, bool ismapped)
{
    if (ismapped)
        munmap ((void *)image, image->size);
    else
        free ((void *)image);
}

yo_prog_t *
yo_proginit (yo_ctx_t *c, const yo_image_t *image, bool ismapped)
{
    yo_dev_t *d = c->dev;
    yo_prog_t *p = calloc (1, sizeof *p);
    size_t size = yo_numof (image, yo_partdata);

    if (!p)
        return imagefree (image, ismapped), NULL;

    p->image = image;
    p->ismapped = ismapped;
    p->refs = 1;
    p->next = c->progs;
    c->progs = p;

    if (image->nsteps && !(p->code = d->ops->load (d, image)))
        return yo_progfree (c, p), NULL;

    if (size && !(p->data = yo_devalloc (d, size)))
        yo_fail ("there is no memory for the constants of a kernel");

    if (size
        && (!p->data
            || d->ops->write (d, p->data, yo_get (image, char, yo_partdata),
                              size)))
        return yo_progfree (c, p), NULL;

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
        c->dev->ops->unload (c->dev, p->code);

    yo_devfree (c->dev, p->data, yo_numof (p->image, yo_partdata));
    imagefree (p->image, p->ismapped);
    free (p);
}

int
yo_fnsave (yo_fn_t *f, yo_writer_t write, void *user)
{
    if (yo_compile (f))
        return -1;

    const yo_image_t *image = f->prog->image;

    return write (user, image, image->size)
               ? yo_fail ("the kernel could not be written")
               : 0;
}

yo_fn_t *
yo_fnload (yo_ctx_t *c, const void *bytes, size_t size)
{
    /* The bytes may have any alignment, and go away.  */
    yo_image_t *image = malloc (size + !size);

    if (!image || !bytes)
        return free (image), yo_fail ("a kernel needs bytes to load"), NULL;

    memcpy (image, bytes, size);

    if (!yo_check (c, image, size))
        return free (image), NULL;

    yo_prog_t *p = yo_proginit (c, image, false);
    yo_fn_t *f = p ? yo_fnnew (c, NULL) : NULL;

    if (!f)
        return p ? yo_progfree (c, p) : (void)0, NULL;

    f->prog = p;
    f->args = yo_get (image, yo_arginfo_t, yo_partargs);
    f->nargs = yo_numof (image, yo_partargs);
    f->ndyn = image->ndyn;

    return f;
}

/* Lengths and memory.  */

uint64_t
yo_place (yo_range_t *ranges, uint32_t count)
{
    /* Large ranges come first, and each takes the smallest gap that is free as
       long as it lives.  PLACED has those that have a place, sorted by it. */
    yo_range_t **placed = malloc ((count + 1) * sizeof *placed);
    uint64_t all = 0, above = UINT64_MAX;
    uint32_t n = 0;

    if (!placed)
        return UINT64_MAX;

    while (n < count)
    {
        /* All ranges of the largest size that is left, in their order.  */
        uint64_t size = 0;

        for (uint32_t i = 0; i < count; i++)
            if (ranges[i].first != UINT32_MAX && ranges[i].size < above
                && ranges[i].size > size)
                size = ranges[i].size;

        if (!size)
            break;

        above = size;

        for (uint32_t i = 0; i < count; i++)
        {
            yo_range_t *r = &ranges[i];
            uint64_t best = UINT64_MAX, bestgap = UINT64_MAX, end = 0;
            uint32_t to = n;

            if (r->first == UINT32_MAX || r->size != size)
                continue;

            for (uint32_t j = 0; j < n; j++)
            {
                const yo_range_t *o = placed[j];

                if (o->last < r->first || o->first > r->last)
                    continue;

                uint64_t gap = o->at > end ? o->at - end : 0;

                if (gap >= size && gap < bestgap)
                {
                    best = end;
                    bestgap = gap;
                }

                if (o->at + o->size > end)
                    end = o->at + o->size;
            }

            r->at = bestgap == UINT64_MAX ? end : best;

            if (r->at + size > all)
                all = r->at + size;

            for (; to && placed[to - 1]->at >= r->at; to--)
                placed[to] = placed[to - 1];

            placed[to] = r;
            n++;
        }
    }

    free (placed);

    return all;
}

/* Return the bytes of BITS times the N lengths at WORDS.  */
static uint64_t
actualsize (uint64_t bits, const int64_t *words, uint32_t n,
            const int64_t *known)
{
    for (uint32_t i = 0; i < n; i++)
        bits *= (uint64_t)yo_actual (words[i], known);

    return (bits + 7) / 8;
}

/* Finish the copy WORDS of the lists of the step C, whose lengths are KNOWN
   now.  */
static void
resolvestep (yo_cmd_t *c, int64_t *words, const int64_t *known, bool isgpu)
{
    int64_t *nums = words + c->words + c->nslots, *list = nums + 2 * c->nnums;
    int64_t together = 1;

    for (uint32_t i = 0; i < c->nwork; i += 2 + (uint32_t)list[i + 1])
    {
        double more = (double)list[i] / 32;

        for (int64_t j = 0; j < list[i + 1]; j++)
            more *= (double)yo_actual (list[i + 2 + j], known);

        c->work += (int64_t)(more < 1e15 ? more : 1e15) + 1;
    }

    list += c->nwork;

    for (uint32_t i = 0; i < c->nunits; i++)
        c->size *= (yo_actual (list[2 * i], known) + list[2 * i + 1] - 1)
                   / list[2 * i + 1];

    /* The compiler made the smallest units that are possible.  As many as with
       known lengths are enough.  */
    if (c->nunits && !isgpu)
    {
        int64_t want = c->work / 500;

        want = want < 1 ? 1 : want > c->most ? c->most : want;
        together = (c->size + want - 1) / want;
        together += !together;
        c->size = (c->size + together - 1) / together;
    }

    for (uint32_t i = 0; i < c->nnums; i++)
    {
        int64_t *num = nums + 2 * i;

        if (num[0] == yo_numlen)
            num[1] = yo_actual (num[1], known);
        else if (num[0] == yo_numunits)
            num[1] = isgpu ? c->size : together;
    }
}

/* Make the plan of F for the lengths in F->known.  */
static int
resolve (yo_fn_t *f)
{
    const yo_image_t *image = f->prog->image;
    yo_plan_t *plan = &f->plan;
    uint32_t ncmds = yo_numof (image, yo_partcmds);
    uint32_t nslots = yo_numof (image, yo_partslots);
    uint32_t nranges = yo_numof (image, yo_partranges);
    yo_cmd_t *cmds = (yo_cmd_t *)plan->cmds;
    yo_slot_t *slots = (yo_slot_t *)plan->slots;
    int64_t *words = (int64_t *)plan->words, *known = f->known;
    yo_range_t *ranges = (yo_range_t *)(words + yo_numof (image, yo_partwords));
    const yo_derived_t *derived = yo_get (image, yo_derived_t, yo_partderived);

    memcpy (cmds, yo_get (image, char, yo_partcmds), ncmds * sizeof *cmds);
    memcpy (slots, yo_get (image, char, yo_partslots), nslots * sizeof *slots);
    memcpy (words, yo_get (image, char, yo_partwords),
            yo_numof (image, yo_partwords) * sizeof *words);

    memcpy (ranges, yo_get (image, char, yo_partranges),
            nranges * sizeof *ranges);

    for (uint32_t i = 0; i < yo_numof (image, yo_partderived); i++)
    {
        int64_t n = yo_actual (derived[i].n, known);

        known[f->ndyn + i]
            = n / derived[i].divisor * derived[i].factor + n * derived[i].keep;
    }

    for (uint32_t i = 0; i < nranges; i++)
        if (ranges[i].nlens)
            ranges[i].size = yo_roundup (actualsize (ranges[i].size,
                                                     words + ranges[i].words,
                                                     ranges[i].nlens, known),
                                         yo_align);

    plan->tmp = yo_place (ranges, nranges);

    if (plan->tmp == UINT64_MAX)
        return yo_fail ("there is no memory for a launch");

    for (uint32_t i = 0; i < nslots; i++)
        if (slots[i].origin == yo_fromarena)
            slots[i].value = ranges[slots[i].value].at;

    for (uint32_t i = 0; i < ncmds; i++)
        if (cmds[i].kind == yo_cmdstep)
            resolvestep (&cmds[i], words, known, f->c->dev->target.isgpu);
        else if (cmds[i].nlens)
            cmds[i].size = (int64_t)actualsize ((uint64_t)cmds[i].size,
                                                words + cmds[i].words,
                                                cmds[i].nlens, known);

    return 0;
}

/* Allocate what the launches of F need, in one block.  */
static int
reserve (yo_fn_t *f)
{
    const yo_image_t *image = f->prog->image;
    size_t nslots = yo_numof (image, yo_partslots);
    size_t nknown = f->ndyn + yo_numof (image, yo_partderived);
    size_t size = (f->nargs + nslots + nknown) * 8;
    size_t open = yo_numof (image, yo_partcmds) * sizeof (yo_cmd_t)
                  + nslots * sizeof (yo_slot_t)
                  + yo_numof (image, yo_partwords) * sizeof (int64_t)
                  + yo_numof (image, yo_partranges) * sizeof (yo_range_t);

    char *all = calloc (1, size + (image->isopen ? open : 0) + 8);

    if (!all)
        return yo_fail ("there is no memory for a launch");

    f->bufs = (yo_buf_t **)all;
    f->slots = (void **)(f->bufs + f->nargs);
    f->known = (int64_t *)(f->slots + nslots);
    f->plan.tmp = image->tmp;

    if (image->isopen)
    {
        f->plan.cmds = (yo_cmd_t *)(all + size);
        f->plan.slots
            = (yo_slot_t *)(f->plan.cmds + yo_numof (image, yo_partcmds));

        f->plan.words = (int64_t *)(f->plan.slots + nslots);
    }
    else
    {
        f->plan.cmds = yo_get (image, yo_cmd_t, yo_partcmds);
        f->plan.slots = yo_get (image, yo_slot_t, yo_partslots);
        f->plan.words = yo_get (image, int64_t, yo_partwords);
    }

    return 0;
}

/* Launches.  */

/* Find the dynamic lengths KNOWN in the shape of argument I, or check those
   that are known already.  */
static int
matchshape (yo_fn_t *f, int i, const yo_buf_t *b, int64_t *known)
{
    const yo_arginfo_t *arg = &f->args[i];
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
            return yo_fail (
                "buffer %d does not fit to the others: its dimension "
                "of length %lld should have %lld",
                i, (long long)have, (long long)yo_actual (want, known));

        *n = now;
    }

    return same ? 0
                : yo_fail ("buffer %d has another shape than the argument", i);
}

/* Check that the buffers ARGS fit to F, and find the dynamic lengths.  */
static int
checkargs (yo_fn_t *f, int count, yo_buf_t *const *args, int64_t *known)
{
    const yo_image_t *image = f->prog->image;
    const yo_limit_t *limits = yo_get (image, yo_limit_t, yo_partlimits);

    if ((uint32_t)count != f->nargs)
        return yo_fail ("the kernel has %u arguments, but got %d buffers",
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

        if (matchshape (f, i, b, known))
            return -1;
    }

    for (uint32_t i = 0; i < yo_numof (image, yo_partlimits); i++)
        if (yo_actual (limits[i].last, known)
            >= yo_actual (limits[i].size, known))
            return yo_fail (
                "the kernel reaches position %lld of a dimension of "
                "length %lld",
                (long long)yo_actual (limits[i].last, known),
                (long long)yo_actual (limits[i].size, known));

    /* Nothing that the kernel stores into is also another argument.  */
    for (int out = 0; out < count; out++)
        for (int i = 0; i < count && f->args[out].isout; i++)
        {
            const char *a = args[i]->ptr, *b = args[out]->ptr;

            if (i != out && a < b + args[out]->size && b < a + args[i]->size)
                return yo_fail (
                    "the kernel stores into buffer %d, which shares "
                    "memory with buffer %d",
                    out, i);
        }

    return 0;
}

/* Check the buffers ARGS, and find the memory of the slots for them.  */
static int
prepare (yo_fn_t *f, int count, yo_buf_t *const *args)
{
    yo_ctx_t *c = f->c;
    const yo_image_t *image = f->prog->image;
    int64_t known[f->ndyn + 1];
    bool isnew = !f->bufs;

    memset (known, 0, sizeof known);
    f->epoch = 0;

    if (checkargs (f, count, args, known) || (isnew && reserve (f)))
        return -1;

    if (image->isopen
        && (isnew || memcmp (known, f->known, f->ndyn * sizeof *known)))
    {
        memcpy (f->known, known, f->ndyn * sizeof *known);

        if (resolve (f))
            return f->known[0] = 0, -1;
    }

    if (f->plan.tmp > c->arenasize)
    {
        /* Launches that use the old one still finish.  */
        yo_devfree (c->dev, c->arena, c->arenasize);
        c->epoch++;
        c->arenasize = 0;
        c->arena = yo_devalloc (c->dev, f->plan.tmp);

        if (!c->arena)
            return yo_fail (
                "there is no memory for %zu bytes of temporary values",
                (size_t)f->plan.tmp);

        c->arenasize = f->plan.tmp;
    }

    for (uint32_t i = 0; i < yo_numof (image, yo_partslots); i++)
    {
        yo_slot_t slot = f->plan.slots[i];

        f->slots[i] = slot.origin == yo_fromarg ? args[slot.value]->ptr
                      : slot.origin == yo_fromarena
                          ? c->arena + slot.value
                          : f->prog->data + slot.value;
    }

    if (count)
        memcpy (f->bufs, args, (size_t)count * sizeof *args);

    f->epoch = c->epoch;

    return 0;
}

/* Copy from slot A to slot B, or only the pieces.  */
static int
copy (yo_dev_t *d, const yo_cmd_t *c, const int64_t *words, char *from,
      char *to)
{
    if (from == to)
        return 0;

    if (!c->npieces)
        return d->ops->copy (d, to, from, (size_t)c->size);

    for (uint32_t i = 0; i < c->npieces; i++, words += 4)
        for (int64_t j = 0; j < words[3]; j++)
        {
            int64_t at = words[0] + j * words[2];

            if (d->ops->copy (d, to + at, from + at, (size_t)words[1]))
                return -1;
        }

    return 0;
}

int
yo_launchv (yo_fn_t *f, int count, yo_buf_t *const *args)
{
    if (!f || !f->prog)
        if (yo_compile (f))
            return -1;

    /* Most launches have the buffers of the one before.  */
    yo_ctx_t *ctx = f->c;
    bool again = f->epoch == ctx->epoch && (uint32_t)count == f->nargs;

    for (int i = 0; i < count && again; i++)
        again = args[i] == f->bufs[i];

    if (!again && prepare (f, count, args))
        return -1;

    const yo_image_t *image = f->prog->image;
    const yo_cmd_t *cmds = f->plan.cmds;
    yo_dev_t *d = ctx->dev;
    uint32_t ncmds = yo_numof (image, yo_partcmds), depth = 0;
    uint32_t nslots = yo_numof (image, yo_partslots);
    void *slots[nslots + 1];
    bool flags[image->nflags + 1];

    struct
    {
        uint32_t begin;
        int64_t i;
    } loops[yo_maxdepth];

    for (uint32_t i = 0; i < nslots; i++)
        slots[i] = f->slots[i];

    for (uint32_t at = 0; at < ncmds; at++)
    {
        const yo_cmd_t *c = &cmds[at];
        const int64_t *words = f->plan.words + c->words;

        switch (c->kind)
        {
        case yo_cmdstep:
        {
            uint64_t list[c->nslots + c->nnums + 1];

            for (uint32_t i = 0; i < c->nslots; i++)
                list[i] = (uintptr_t)slots[words[i]];

            words += c->nslots;

            for (uint32_t i = 0; i < c->nnums; i++)
                list[c->nslots + i] = (uint64_t)(words[2 * i] == yo_numloop
                                                     ? loops[words[2 * i + 1]].i
                                                     : words[2 * i + 1]);

            if (d->ops->run (d, f->prog->code, c->a, list, c->nslots, c->nnums,
                             c->size, c->work))
                return -1;

            break;
        }
        case yo_cmdcopy:
            if (copy (d, c, words + c->nlens, slots[c->a], slots[c->b]))
                return -1;

            break;
        case yo_cmdloop:
            if (c->size && (c->a == yo_noflag || flags[c->a]))
            {
                loops[depth].begin = at;
                loops[depth++].i = 0;
            }
            else
                at += c->b + 1;

            break;
        case yo_cmdend:
            if (++loops[depth - 1].i < cmds[loops[depth - 1].begin].size
                && (c->a == yo_noflag || flags[c->a]))
                at = loops[depth - 1].begin;
            else
                depth--;

            break;
        case yo_cmdswap:
        {
            void *old = slots[c->a];

            slots[c->a] = slots[c->b];
            slots[c->b] = old;
            break;
        }
        case yo_cmdtest:
        {
            uint8_t bit = 0;

            if (d->ops->read (d, &bit, slots[c->a], 1))
                return -1;

            flags[c->b] = bit & 1;
            break;
        }
        case yo_cmdif:
            at += flags[c->a] ? 0 : (uint32_t)c->size;
            break;
        case yo_cmdelse:
            at += (uint32_t)c->size;
            break;
        }
    }

    return 0;
}
