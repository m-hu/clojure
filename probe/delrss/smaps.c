/* Probe shim (throwaway, #291): copies this process's /proc/self/smaps to the
 * file named by $SMAPS_OUT when the process exits (destructors run in exit()). */
#include <stdio.h>
#include <stdlib.h>

__attribute__((destructor)) static void dump_smaps(void) {
    const char *path = getenv("SMAPS_OUT");
    if (!path)
        return;
    FILE *in = fopen("/proc/self/smaps", "r");
    FILE *out = fopen(path, "w");
    if (!in || !out) {
        if (in)
            fclose(in);
        if (out)
            fclose(out);
        return;
    }
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, in)) > 0)
        fwrite(buf, 1, n, out);
    fclose(in);
    fclose(out);
}
