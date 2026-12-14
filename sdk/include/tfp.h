#ifndef TFP_H
#define TFP_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct TfpSession TfpSession;
typedef struct { uint8_t *data; size_t len; } TfpBuffer;
/* ABI v1. Status 0=success, 1=error. JSON and errors are UTF-8, not NUL terminated.
   Buffers are owned by Rust; free once with tfp_buffer_free. Handles are exclusive:
   do not call concurrently, reuse after destroy, or free with another allocator.
   Inputs are borrowed for the call. Null input permitted only with length zero.
   Output arguments must be writable. point: 0=manifest default,1=mean,2=median. */
uint32_t tfp_abi_version(void);
/* Open a standalone .tfpb model without an external receipt (verifies embedded CRC32 and serving contract). */
int32_t tfp_open(const uint8_t*,size_t,TfpSession**,TfpBuffer*);
int32_t tfp_create(const uint8_t*,size_t,const uint8_t*,size_t,TfpSession**,TfpBuffer*);
int32_t tfp_predict(TfpSession*,const uint8_t*,size_t,uint32_t,TfpBuffer*);
/* Highest supported column packet version; ABI 1 remains unchanged. */
uint32_t tfp_column_packet_version(void);
/* TPC1/TPC2 column packet, same bounds and structured answers. */
int32_t tfp_predict_columns(TfpSession*,const uint8_t*,size_t,uint32_t,TfpBuffer*);
/* TPC1/TPC2 input -> owned TPA1 answer packet; errors remain UTF-8. */
int32_t tfp_predict_arrays(TfpSession*,const uint8_t*,size_t,uint32_t,TfpBuffer*);
/* Hosted request text ({"records":[rows]} or {"model":id,"input":[rows]|row}) read once into the columns
   tfp_predict_columns decodes. Status 0: answer in the buffer, row count in the last argument. Status 1: UTF-8
   error. Status 2: not handled, buffer empty, nothing predicted; run the existing path. Arguments: handle, request,
   length, model id the body must name (null with length 0: none), length, caller row bound (0: none), point,
   answer, rows. tfp_info "request_versions" lists the versions a model answers; older SDKs lack this symbol. */
int32_t tfp_predict_request(TfpSession*,const uint8_t*,size_t,const uint8_t*,size_t,uint32_t,uint32_t,TfpBuffer*,uint32_t*);
/* Independent handle and scratch; immutable weights shared. The fork starts with the source's answer options. */
int32_t tfp_fork(const TfpSession*,TfpSession**,TfpBuffer*);
/* Answer options of one handle; the flags replace its previous ones (0: the default answers). With
   TFP_ANSWER_OMIT_SERVING_CONTRACT every prediction answer of the handle (tfp_predict, tfp_predict_columns,
   tfp_predict_request, and the TPA1 metadata of tfp_predict_arrays) leaves out the "serving_contract" member
   (omitted, never null). "self_contained" and everything else stay: a JSON answer is the default one without that
   last member, and a TPA1 packet keeps its data section and every other header member (its header length and
   padding follow the shorter header). tfp_info still returns the contract. Status 0: applied, error buffer empty. Status 1: refused (null handle or unknown bits), options
   unchanged, UTF-8 error; nothing is written when the error pointer is null. Exclusive like tfp_predict; allocates
   nothing when applied. Older SDKs lack this symbol and always include the contract. */
#define TFP_ANSWER_OMIT_SERVING_CONTRACT 1u
int32_t tfp_set_answer_options(TfpSession*,uint32_t,TfpBuffer*);
/* Per-row local feature attributions (fast occlusion or antithetic PermSHAP). Zero extra bytes in .tfpb. */
int32_t tfp_explain(TfpSession*,const uint8_t*,size_t,TfpBuffer*);
/* Analytical reverse-mode input gradients for numeric columns. Zero extra bytes in .tfpb. */
int32_t tfp_grad(TfpSession*,const uint8_t*,size_t,TfpBuffer*);
int32_t tfp_info(const TfpSession*,TfpBuffer*);
void tfp_destroy(TfpSession*);
void tfp_buffer_free(TfpBuffer);
#ifdef __cplusplus
}
#endif
#endif
