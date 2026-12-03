/* A ready JSON CLI and minimal C consumer of the native SDK. */
#include "tfp.h"
#ifndef TFP_SDK_VERSION
#include "tfp_version.h"
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t *data; size_t len; } Input;

/* Model files have no size ceiling: read_input's model limit is SIZE_MAX. The optional receipt and
   rows keep their 64 KiB and 4 MiB request bounds. Sizes use 64-bit file offsets where `long` is 32 bits. */
static int read_input(const char *path, size_t limit, Input *out) {
    FILE *file = fopen(path, "rb");
#if defined(_WIN32)
    __int64 size;
    if (!file) return 0;
    if (_fseeki64(file, 0, SEEK_END) || (size = _ftelli64(file)) < 0 ||
        (unsigned __int64)size > limit || _fseeki64(file, 0, SEEK_SET)) {
#else
    long size;
    if (!file) return 0;
    if (fseek(file, 0, SEEK_END) || (size = ftell(file)) < 0 ||
        (unsigned long)size > limit || fseek(file, 0, SEEK_SET)) {
#endif
        fclose(file); return 0;
    }
    out->len = (size_t)size;
    out->data = malloc(out->len ? out->len : 1);
    if (!out->data) { fclose(file); return 0; }
    if (fread(out->data, 1, out->len, file) != out->len) {
        free(out->data); out->data = NULL; fclose(file); return 0;
    }
    fclose(file); return 1;
}

static int usage(void) {
    fputs("usage: tfp-run MODEL.tfpb ROWS.json [--point mean|median] [--receipt RECEIPT.json]\n"
          "       tfp-run MODEL.tfpb --info [--receipt RECEIPT.json]\n"
          "       tfp-run MODEL.tfpb RECEIPT.json ROWS.json [--point mean|median]\n"
          "       tfp-run MODEL.tfpb RECEIPT.json --info\n", stderr);
    return 2;
}

int main(int argc, char **argv) {
    Input model = {0}, receipt = {0}, request = {0};
    TfpSession *session = NULL;
    TfpBuffer output = {0};
    const char *pos[3] = {NULL, NULL, NULL};
    const char *model_path = NULL, *receipt_path = NULL, *rows_path = NULL;
    uint32_t point = 0;
    int result = 2, info = 0, has_point = 0, npos = 0, i;
    if (argc == 2 && !strcmp(argv[1], "--help")) { usage(); return 0; }
    if (argc == 2 && !strcmp(argv[1], "--version")) {
        printf("tfp-run %s (ABI %u)\n", TFP_SDK_VERSION, (unsigned)tfp_abi_version()); return 0;
    }
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--info")) {
            if (info) return usage();
            info = 1;
        } else if (!strcmp(argv[i], "--point")) {
            if (has_point || i + 1 >= argc) return usage();
            has_point = 1;
            i++;
            if (!strcmp(argv[i], "mean")) point = 1;
            else if (!strcmp(argv[i], "median")) point = 2;
            else return usage();
        } else if (!strcmp(argv[i], "--receipt")) {
            if (receipt_path || i + 1 >= argc) return usage();
            receipt_path = argv[++i];
        } else if (argv[i][0] == '-') {
            return usage();
        } else {
            if (npos >= 3) return usage();
            pos[npos++] = argv[i];
        }
    }
    if (info) {
        if (has_point) return usage();
        if (npos == 1) {
            model_path = pos[0];
        } else if (npos == 2 && !receipt_path) {
            model_path = pos[0];
            receipt_path = pos[1];
        } else {
            return usage();
        }
    } else {
        if (npos == 2) {
            model_path = pos[0];
            rows_path = pos[1];
        } else if (npos == 3 && !receipt_path) {
            model_path = pos[0];
            receipt_path = pos[1];
            rows_path = pos[2];
        } else {
            return usage();
        }
    }
    if (!read_input(model_path, SIZE_MAX, &model) ||
        (receipt_path && !read_input(receipt_path, 65536, &receipt)) ||
        (!info && !read_input(rows_path, 4u*1024u*1024u, &request))) {
        fputs("could not read model, bounded receipt or bounded rows file\n", stderr);
        goto done;
    }
    if (tfp_abi_version() != 1) {
        fputs("unsupported SDK C ABI\n", stderr); goto done;
    }
    if (receipt_path
            ? tfp_create(model.data, model.len, receipt.data, receipt.len, &session, &output)
            : tfp_open(model.data, model.len, &session, &output)) {
        result = 1; goto runtime_error;
    }
    tfp_buffer_free(output); output = (TfpBuffer){0};
    if (info ? tfp_info(session, &output) : tfp_predict(session, request.data, request.len, point, &output)) {
        result = 1; goto runtime_error;
    }
    if (fwrite(output.data, 1, output.len, stdout) != output.len || fputc('\n', stdout) == EOF || fflush(stdout)) {
        fputs("could not write JSON answer\n", stderr); goto done;
    }
    result = 0; goto done;
runtime_error:
    if (output.len) fwrite(output.data, 1, output.len, stderr);
    fputc('\n', stderr);
done:
    tfp_buffer_free(output);
    if (session) tfp_destroy(session);
    free(model.data); free(receipt.data); free(request.data);
    return result;
}
