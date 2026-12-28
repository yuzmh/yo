/* buf.c - Contexts and buffers.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "core.h"
#include <stdlib.h>
#include <string.h>

/* Contexts.  */

unsigned
yo_count (const char *kind)
{
    if (kind && !strcmp (kind, "rocm"))
        return yo_countrocm ();

    return kind && !strcmp (kind, "cpu");
}

yo_ctx_t *
yo_openx (const char *name, unsigned threads, unsigned flags)
{
    yo_dev_t *dev = NULL;
    char *end = NULL;

    if (!name)
        return yo_fail ("a context needs the name of a device"), NULL;

    if (!strcmp (name, "cpu"))
        dev = yo_opencpu (threads);
    else if (!strcmp (name, "rocm"))
        dev = yo_openrocm (0);
    else if (!strncmp (name, "rocm:", 5) && name[5] >= '0' && name[5] <= '9')
    {
        unsigned long i = strtoul (name + 5, &end, 10);

        if (!*end && i < 1024)
            dev = yo_openrocm ((int)i);
        else
            end = NULL;
    }

    if (!dev && !end && strcmp (name, "cpu") && strcmp (name, "rocm"))
        yo_fail ("there is no device \"%s\"; use \"cpu\" or \"rocm:0\"", name);

    if (!dev)
        return NULL;

    yo_ctx_t *c = calloc (1, sizeof *c);

    if (!c)
        return dev->ops->close (dev), NULL;

    yo_target_t *t = &dev->target;

    t->hash = yo_hash (t->triple, strlen (t->triple)) * 3
              + yo_hash (t->cpu, strlen (t->cpu)) * 5
              + yo_hash (t->features, strlen (t->features)) * 7 + t->vectormath;

    c->dev = dev;
    c->epoch = 1;
    c->nocache = flags & yo_nocache;

    return c;
}

static void
freearena (yo_ctx_t *c)
{
    yo_devfree (c->dev, c->arena, c->arenasize);
    c->arena = NULL;
    c->arenasize = 0;
    c->epoch++;
}

void
yo_close (yo_ctx_t *c)
{
    if (!c)
        return;

    yo_dev_t *d = c->dev;

    d->ops->sync (d);

    while (c->fns)
        yo_fnfree (c->fns);

    while (c->bufs)
        yo_buffree (c->bufs);

    freearena (c);

    if (c->ir)
        yo_irfree (c);

    yo_devshrink (d, 0);
    free (d->spare);
    d->ops->close (d);
    free (c);
}

int
yo_sync (yo_ctx_t *c)
{
    return c->dev->ops->sync (c->dev);
}

int
yo_idle (yo_ctx_t *c)
{
    return c->dev->ops->idle (c->dev);
}

void
yo_trim (yo_ctx_t *c)
{
    /* The next launch gets a new arena.  */
    freearena (c);
    yo_devshrink (c->dev, 0);
}

const yo_info_t *
yo_device (yo_ctx_t *c)
{
    return &c->dev->info;
}

size_t
yo_memused (yo_ctx_t *c)
{
    size_t size = c->dev->used + c->dev->kept;

    for (yo_prog_t *p = c->progs; p; p = p->next)
        size += p->image->size;

    return size;
}

int
yo_supports (yo_ctx_t *c, yo_type_t type)
{
    return yo_typebits (type) && yo_typeok (c, type);
}

void *
yo_queue (yo_ctx_t *c)
{
    return c->dev->ops->queue (c->dev);
}

/* Buffers.  */

/* Return the bytes of a buffer, or 0 after an error.  */
static size_t
checkshape (yo_type_t type, int rank, const int64_t *shape)
{
    if (rank < 0 || rank > yo_maxrank)
        return yo_fail ("a buffer has 0 to %d dimensions", yo_maxrank), 0;

    if (!yo_typebits (type))
        return yo_fail ("a buffer needs a valid type"), 0;

    for (int i = 0; i < rank; i++)
        if (shape[i] < 1)
            return yo_fail ("dimension %d of a buffer is less than 1", i), 0;

    size_t size = yo_shapesize (type, rank, shape);

    if (!size)
        yo_fail ("the buffer is too large");

    return size;
}

static yo_buf_t *
addbuf (yo_ctx_t *c, yo_type_t type, int rank, const int64_t *shape,
        size_t size, void *ptr, bool isown)
{
    yo_buf_t *b = malloc (sizeof *b + (size_t)rank * sizeof *shape);

    if (!b)
    {
        if (isown)
            yo_devfree (c->dev, ptr, size);

        return yo_fail ("there is no memory for a buffer"), NULL;
    }

    *b = (yo_buf_t){ c, NULL, c->bufs, ptr, size, type, (int16_t)rank, isown };

    if (rank)
        memcpy (b->dims, shape, (size_t)rank * sizeof *shape);

    if (c->bufs)
        c->bufs->prev = b;

    return c->bufs = b;
}

yo_buf_t *
yo_bufnewv (yo_ctx_t *c, yo_type_t type, int rank, const int64_t *shape)
{
    size_t size = checkshape (type, rank, shape);

    if (!size)
        return NULL;

    void *ptr = yo_devalloc (c->dev, size);

    if (!ptr)
        return yo_fail ("there is no memory for a buffer of %zu bytes", size),
               NULL;

    return addbuf (c, type, rank, shape, size, ptr, true);
}

yo_buf_t *
yo_bufwrapv (yo_ctx_t *c, void *ptr, yo_type_t type, int rank,
             const int64_t *shape)
{
    size_t size = checkshape (type, rank, shape);

    if (!size)
        return NULL;

    if (!ptr || (uintptr_t)ptr % yo_align)
        return yo_fail ("the memory of a buffer has to be aligned to %d bytes",
                        yo_align),
               NULL;

    return addbuf (c, type, rank, shape, size, ptr, false);
}

yo_buf_t *
yo_bufsub (yo_buf_t *b, int64_t first, int64_t count)
{
    if (!b || !b->rank)
        return yo_fail ("a part needs a buffer with a dimension"), NULL;

    if (first < 0 || count < 1 || first > b->dims[0]
        || count > b->dims[0] - first)
        return yo_fail ("the part reaches out of the %lld rows",
                        (long long)b->dims[0]),
               NULL;

    /* This does not overflow, as the whole buffer has more bits.  */
    uint64_t bits = yo_typebits (b->type) * (uint64_t)first;
    int64_t shape[yo_maxrank] = { count };

    for (int i = 1; i < b->rank; i++)
        bits *= (uint64_t)(shape[i] = b->dims[i]);

    if (bits % (8 * yo_align))
        return yo_fail ("a part has to begin at a multiple of %d bytes",
                        yo_align),
               NULL;

    return addbuf (b->c, b->type, b->rank, shape,
                   yo_shapesize (b->type, b->rank, shape),
                   (char *)b->ptr + bits / 8, false);
}

void
yo_buffree (yo_buf_t *b)
{
    if (!b)
        return;

    *(b->prev ? &b->prev->next : &b->c->bufs) = b->next;

    if (b->next)
        b->next->prev = b->prev;

    if (b->isown)
        yo_devfree (b->c->dev, b->ptr, b->size);

    b->c->epoch++;
    free (b);
}

/* Check that B has SIZE bytes from the byte AT on.  */
static int
checkpart (const yo_buf_t *b, size_t at, size_t size)
{
    if (!b)
        return yo_fail ("the buffer is null");

    if (at > b->size || size > b->size - at)
        return yo_fail (
            "%zu bytes from byte %zu are more than the %zu bytes of "
            "the buffer",
            size, at, b->size);

    return 0;
}

int
yo_bufwrite (yo_buf_t *b, size_t at, const void *from, size_t size)
{
    if (checkpart (b, at, size))
        return -1;

    if (!from)
        return yo_fail ("a write needs memory to read from");

    yo_dev_t *d = b->c->dev;

    return d->ops->write (d, (char *)b->ptr + at, from, size);
}

int
yo_bufread (yo_buf_t *b, size_t at, void *to, size_t size)
{
    if (checkpart (b, at, size))
        return -1;

    if (!to)
        return yo_fail ("a read needs memory to write to");

    yo_dev_t *d = b->c->dev;

    return d->ops->read (d, to, (char *)b->ptr + at, size);
}

int
yo_bufcopy (yo_buf_t *b, size_t at, yo_buf_t *from, size_t fromat, size_t size)
{
    if (checkpart (from, fromat, size) || checkpart (b, at, size))
        return -1;

    if (from->c != b->c)
        return yo_fail ("a copy needs buffers of one context");

    char *to = (char *)b->ptr + at, *source = (char *)from->ptr + fromat;

    if (size && to < source + size && source < to + size)
        return yo_fail ("the parts of a copy overlap");

    yo_dev_t *d = b->c->dev;

    return size ? d->ops->copy (d, to, source, size) : 0;
}

int
yo_buffill (yo_buf_t *b, uint8_t byte)
{
    if (checkpart (b, 0, 0))
        return -1;

    yo_dev_t *d = b->c->dev;

    return d->ops->fill (d, b->ptr, byte, b->size);
}

void *
yo_bufptr (yo_buf_t *b)
{
    return b->ptr;
}

void *
yo_bufdata (yo_buf_t *b)
{
    return b->c->dev->target.isgpu ? NULL : b->ptr;
}

yo_ctx_t *
yo_bufctx (yo_buf_t *b)
{
    return b->c;
}

size_t
yo_bufsize (yo_buf_t *b)
{
    return b->size;
}

int64_t
yo_bufcount (yo_buf_t *b)
{
    int64_t count = 1;

    for (int i = 0; i < b->rank; i++)
        count *= b->dims[i];

    return count;
}

yo_type_t
yo_buftype (yo_buf_t *b)
{
    return b->type;
}

int
yo_bufrank (yo_buf_t *b)
{
    return b->rank;
}

int64_t
yo_bufdim (yo_buf_t *b, int i)
{
    return i >= 0 && i < b->rank ? b->dims[i] : -1;
}
