/* Static C ABI v1 consumer harness exercising JSON, TPC columns, TPA1 arrays, fork, and refusals. */
#include "tfp.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t *data; size_t len; } Input;

static int read_all(const char *path, Input *out) {
    FILE *file = fopen(path, "rb");
    long size;
    if (!file) return 0;
    if (fseek(file, 0, SEEK_END) || (size = ftell(file)) < 0 || fseek(file, 0, SEEK_SET)) {
        fclose(file); return 0;
    }
    out->len = (size_t)size;
    out->data = malloc(out->len ? out->len : 1);
    if (!out->data) { fclose(file); return 0; }
    if (out->len && fread(out->data, 1, out->len, file) != out->len) {
        free(out->data); out->data = NULL; fclose(file); return 0;
    }
    fclose(file); return 1;
}

static int write_file(const char *path, const uint8_t *data, size_t len) {
    FILE *file = fopen(path, "wb");
    if (!file) return 0;
    int ok = (!len || fwrite(data, 1, len, file) == len);
    if (fclose(file)) ok = 0;
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fputs("expected model, receipt, rows, columns, array-output and point\n", stderr);
        return 2;
    }
    Input model = {0}, receipt = {0}, rows = {0}, columns = {0};
    TfpSession *parent = NULL, *child = NULL, *opened = NULL;
    TfpBuffer info = {0}, answer = {0}, col_answer = {0}, arrays = {0}, child_answer = {0}, open_answer = {0}, explain_out = {0}, grad_out = {0}, err = {0};
    int rc = 1;
    int reject_req = !strcmp(argv[6], "reject-request");
    int reject_load = !strcmp(argv[6], "reject-load");
    uint32_t point = 0;
    if (!strcmp(argv[6], "mean")) point = 1;
    else if (!strcmp(argv[6], "median")) point = 2;
    else if (strcmp(argv[6], "default") && !reject_req && !reject_load) {
        fputs("bad point\n", stderr); return 2;
    }
    if (!read_all(argv[1], &model) || !read_all(argv[2], &receipt) ||
        !read_all(argv[3], &rows) || !read_all(argv[4], &columns)) {
        fputs("failed to read inputs\n", stderr); rc = 2; goto done;
    }
    if (tfp_abi_version() != 1 || tfp_column_packet_version() < 2) {
        fputs("unexpected ABI version\n", stderr); rc = 2; goto done;
    }
    if (tfp_create(model.data, model.len, receipt.data, receipt.len, &parent, &err)) {
        if (err.len) fwrite(err.data, 1, err.len, stderr);
        fputc('\n', stderr); goto done;
    }
    if (reject_load) { rc = 0; goto done; }
    if (reject_req) {
        if (tfp_predict(parent, rows.data, rows.len, point, &answer)) {
            if (answer.len) fwrite(answer.data, 1, answer.len, stderr);
            fputc('\n', stderr); goto done;
        }
        rc = 0; goto done;
    }
    if (tfp_info(parent, &info) ||
        tfp_predict(parent, rows.data, rows.len, point, &answer) ||
        tfp_predict_columns(parent, columns.data, columns.len, point, &col_answer) ||
        tfp_predict_arrays(parent, columns.data, columns.len, point, &arrays)) {
        fputs("prediction or info failed\n", stderr); goto done;
    }
    if (col_answer.len != answer.len || (answer.len && memcmp(col_answer.data, answer.data, answer.len))) {
        fputs("predict_columns differs from predict\n", stderr); goto done;
    }
    if (tfp_open(model.data, model.len, &opened, &err) ||
        tfp_predict(opened, rows.data, rows.len, point, &open_answer)) {
        fputs("tfp_open standalone predict failed\n", stderr); goto done;
    }
    tfp_destroy(opened); opened = NULL;
    if (open_answer.len != answer.len || (answer.len && memcmp(open_answer.data, answer.data, answer.len))) {
        fputs("tfp_open answer differs from tfp_create\n", stderr); goto done;
    }
    /* Verify tfp_explain and tfp_grad link and reject empty rows cleanly in the static musl archive. */
    {
        const char *empty_req = "{\"rows\":[]}";
        if (tfp_explain(parent, (const uint8_t *)empty_req, strlen(empty_req), &explain_out) != 1 || !explain_out.len) {
            fputs("tfp_explain empty-row check failed\n", stderr); goto done;
        }
        if (tfp_grad(parent, (const uint8_t *)empty_req, strlen(empty_req), &grad_out) != 1 || !grad_out.len) {
            fputs("tfp_grad empty-row check failed\n", stderr); goto done;
        }
    }
    if (tfp_fork(parent, &child, &err)) {
        fputs("fork failed\n", stderr); goto done;
    }
    /* Destroy parent before running child; returned buffers must survive both handles. */
    tfp_destroy(parent); parent = NULL;
    if (tfp_predict(child, rows.data, rows.len, point, &child_answer)) {
        fputs("child predict failed\n", stderr); goto done;
    }
    tfp_destroy(child); child = NULL;
    if (child_answer.len != answer.len || (answer.len && memcmp(child_answer.data, answer.data, answer.len))) {
        fputs("fork answer differs from parent\n", stderr); goto done;
    }
    if (!write_file(argv[5], arrays.data, arrays.len)) {
        fputs("failed to write arrays\n", stderr); rc = 2; goto done;
    }
    if ((info.len && fwrite(info.data, 1, info.len, stdout) != info.len) || fputc('\n', stdout) == EOF ||
        (answer.len && fwrite(answer.data, 1, answer.len, stdout) != answer.len) || fputc('\n', stdout) == EOF ||
        fflush(stdout)) {
        fputs("failed to write stdout\n", stderr); rc = 2; goto done;
    }
    rc = 0;
done:
    tfp_buffer_free(err);
    tfp_buffer_free(info);
    tfp_buffer_free(answer);
    tfp_buffer_free(col_answer);
    tfp_buffer_free(arrays);
    tfp_buffer_free(child_answer);
    tfp_buffer_free(open_answer);
    tfp_buffer_free(explain_out);
    tfp_buffer_free(grad_out);
    if (opened) tfp_destroy(opened);
    if (child) tfp_destroy(child);
    if (parent) tfp_destroy(parent);
    free(model.data); free(receipt.data); free(rows.data); free(columns.data);
    return rc;
}
