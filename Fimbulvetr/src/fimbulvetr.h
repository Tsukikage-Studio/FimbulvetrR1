#pragma once
/* Fimbulvetr 稳定 C ABI：供 CLI、UE 插件（FimbulvetrRuntime）与其他宿主链接。
 * 约定：所有函数不向外抛异常；C++ 类型（std::string / 容器 / 类）一律不出现在边界上。 */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FvContext FvContext;

/* 加载 GGUF 模型。threads<=0 取硬件并发；maxCtx<=0 取 GGUF 的 context_length（受其内部上限约束）。
 * 成功返回句柄；失败返回 NULL 并把 UTF-8 错误信息写入 errBuf。 */
FvContext* fvCreate(const char* ggufPath, int threads, int maxCtx, char* errBuf, int errCap);

void fvDestroy(FvContext* ctx);

/* 清空 KV cache，开始新会话。 */
void fvReset(FvContext* ctx);

int fvVocabSize(const FvContext* ctx);
int fvThreadCount(const FvContext* ctx);
/* 1 = 运行期已启用 AVX2 内核；0 = 标量回退。 */
int fvSimdAvx2(const FvContext* ctx);

/* 编码文本（parseSpecial != 0 时识别特殊 token）。
 * 返回所需 token 总数；outIds 非空且 maxIds >= 返回值时写入 outIds。
 * 出错返回负值。 */
int fvEncode(const FvContext* ctx, const char* text, int parseSpecial, int* outIds, int maxIds);

/* 解码 token 序列为 UTF-8（skipSpecial != 0 时跳过特殊 token）。
 * 成功返回写入 outBuf 的字节数（不含结尾 NUL）；outBuf 为空或 outCap 不足时返回所需大小（含 NUL）的负值。 */
int fvDecode(const FvContext* ctx, const int* ids, int nIds, int skipSpecial, char* outBuf, int outCap);

/* 前向一步：喂入 tokenId（位置 pos 从 0 递增），返回长度 = fvVocabSize() 的 logits。
 * 指针在下一次 fvForward / fvReset / fvDestroy 前有效；失败返回 NULL。 */
const float* fvForward(FvContext* ctx, int tokenId, int pos);

#ifdef __cplusplus
}
#endif
