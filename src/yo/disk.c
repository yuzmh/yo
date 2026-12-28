/* disk.c - The cache of compiled kernels.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each file of the folder YO_HOME, or else ~/.yo, is an image, and its name is
   the key.  A process maps it, so that all of them share its memory.  New files
   get their name when they are complete, and nobody ever changes one.
   YO_CACHE=0 turns the cache off.  */

#include "core.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define pathsize 4096

/* Write the name of the file for KEY to PATH, and return the length of the
   folder, which this creates if it is missing.  Return 0 if there is none.
   LLVM only removes old files whose names begin like this.  */
static int
pathof (char path[pathsize], const uint64_t key[2])
{
    const char *own = getenv ("YO_HOME"), *off = getenv ("YO_CACHE");
    const char *home = getenv ("HOME");
    struct stat info;
    int n = 0;

    if (off && !strcmp (off, "0"))
        return 0;

    if (own && *own)
        n = snprintf (path, pathsize, "%s", own);
    else if (home && *home == '/')
        n = snprintf (path, pathsize, "%s/.yo", home);

    if (n <= 0 || n > pathsize - 80)
        return 0;

    /* The files are code that will run, so nobody else may write them.  */
    if ((mkdir (path, 0700) && errno != EEXIST) || stat (path, &info)
        || !S_ISDIR (info.st_mode) || info.st_uid != geteuid ()
        || info.st_mode & (S_IWGRP | S_IWOTH))
        return 0;

    snprintf (path + n, 64, "/llvmcache-%016llx%016llx",
              (unsigned long long)key[0], (unsigned long long)key[1]);

    return n;
}

const yo_image_t *
yo_diskload (yo_ctx_t *c, const uint64_t key[2])
{
    char path[pathsize];
    const yo_image_t *image = NULL;
    struct stat info;

    if (!pathof (path, key))
        return NULL;

    int fd = open (path, O_RDONLY | O_CLOEXEC);

    if (fd >= 0 && !fstat (fd, &info) && info.st_size > 0)
    {
        size_t size = (size_t)info.st_size;
        void *bytes = mmap (NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);

        if (bytes != MAP_FAILED && !(image = yo_check (c, bytes, size)))
            munmap (bytes, size);
    }

    /* The time tells which files are still in use.  */
    if (image)
        futimens (fd, NULL);
    else if (fd >= 0)
        unlink (path);

    if (fd >= 0)
        close (fd);

    if (yo_flag ("YO_LOG"))
        fprintf (stderr, "yo: %s %s\n", image ? "found" : "missed",
                 strrchr (path, '-') + 1);

    return image;
}

void
yo_disksave (const uint64_t key[2], const yo_image_t *image)
{
    /* Problems are not reported, as the kernel works without the cache.  */
    char path[pathsize], new[pathsize + 16];
    int n = pathof (path, key);

    if (!n)
        return;

    snprintf (new, sizeof new, "%s.XXXXXX", path);
    int fd = mkstemp (new);

    if (fd < 0)
        return;

    const char *at = (const char *)image;
    size_t left = image->size;

    while (left)
    {
        ssize_t done = write (fd, at, left);

        if (done <= 0)
            break;

        at += done;
        left -= (size_t)done;
    }

    if (close (fd) || left || rename (new, path))
        unlink (new);
    else
    {
        path[n] = 0;
        yo_prune (path);
    }
}
