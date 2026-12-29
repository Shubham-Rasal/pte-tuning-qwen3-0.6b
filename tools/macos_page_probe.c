// macos_page_probe.c: shows why the 4-KiB MMU path cannot run natively on Apple Silicon macOS.
//   cc -O2 tools/macos_page_probe.c -o build/macos_page_probe && ./build/macos_page_probe backing/weights.bin
// Measured on an M4 Pro, macOS 26.5:
//   getpagesize=16384
//   4KiB MAP_FIXED at +4096 from off 8192: Invalid argument
//   16KiB MAP_FIXED from off 4096: Invalid argument
//   16KiB MAP_FIXED from off 32768: ok
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file of at least 1 MiB>\n", argv[0]); return 1; }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    char *b = mmap(0, 1 << 20, PROT_READ, MAP_SHARED, fd, 0);
    if (b == MAP_FAILED) { perror("mmap"); return 1; }
    printf("getpagesize=%d base=%p\n", getpagesize(), (void *)b);
    void *r = mmap(b + 4096, 4096, PROT_READ, MAP_FIXED | MAP_SHARED, fd, 8192);
    printf("4KiB MAP_FIXED at +4096 from off 8192: %s\n", r == MAP_FAILED ? strerror(errno) : "ok");
    r = mmap(b + 16384, 16384, PROT_READ, MAP_FIXED | MAP_SHARED, fd, 4096);
    printf("16KiB MAP_FIXED from off 4096: %s\n", r == MAP_FAILED ? strerror(errno) : "ok");
    r = mmap(b + 16384, 16384, PROT_READ, MAP_FIXED | MAP_SHARED, fd, 32768);
    printf("16KiB MAP_FIXED from off 32768: %s\n", r == MAP_FAILED ? strerror(errno) : "ok");
    return 0;
}
