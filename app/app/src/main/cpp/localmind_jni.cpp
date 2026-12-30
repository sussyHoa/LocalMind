#include <jni.h>
#include <android/log.h>
#include <atomic>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <cstring>

#include "llama.h"

#define LOG_TAG "LocalMindJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace {

struct EngineState {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    int n_ctx = 2048;
    int n_threads = 4;
    std::atomic<bool> cancel_requested{false};
};

std::string jstring_to_std(JNIEnv* env, jstring jstr) {
    if (!jstr) return "";
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(jstr, chars);
    return out;
}

std::string token_to_string(const llama_vocab* vocab, llama_token token) {
    char buf[256];
    int n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, false);
    if (n < 0) {
        std::vector<char> large(-n + 1);
        n = llama_token_to_piece(vocab, token, large.data(), static_cast<int>(large.size()), 0, false);
        return n > 0 ? std::string(large.data(), n) : "";
    }
    return n > 0 ? std::string(buf, n) : "";
}

void emit_token(JNIEnv* env, jobject callback, jmethodID onToken, const std::string& utf8_buf) {
    jstring jpiece = env->NewStringUTF(utf8_buf.c_str());
    if (jpiece) {
        env->CallVoidMethod(callback, onToken, jpiece);
        env->DeleteLocalRef(jpiece);
    }
}

// Return length of valid complete UTF-8 prefix (avoid JNI NewStringUTF crash on split multi-byte Vietnamese chars)
size_t valid_utf8_prefix_len(const std::string& s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 0;
        if (c < 0x80) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        else { i++; continue; }
        if (i + len > n) break;
        i += len;
    }
    return i;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_localmind_app_inference_LlamaCppEngine_nativeLoadModel(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring jModelPath,
    jint nCtx,
    jint nThreads
) {
    static std::atomic<bool> backend_inited{false};
    if (!backend_inited.exchange(true)) {
        llama_backend_init();
    }

    const std::string model_path = jstring_to_std(env, jModelPath);
    LOGI("Loading GGUF model: %s (n_ctx=%d, n_threads=%d)", model_path.c_str(), nCtx, nThreads);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        LOGE("Failed to load model: %s", model_path.c_str());
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(std::max(512, nCtx));
    cparams.n_batch = 512;
    cparams.n_threads = std::max(1, nThreads);
    cparams.n_threads_batch = std::max(1, nThreads);

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        LOGE("Failed to create llama_context");
        llama_model_free(model);
        return 0;
    }

    auto* state = new EngineState();
    state->model = model;
    state->ctx = ctx;
    state->vocab = llama_model_get_vocab(model);
    state->n_ctx = static_cast<int>(cparams.n_ctx);
    state->n_threads = std::max(1, nThreads);
    return reinterpret_cast<jlong>(state);
}

JNIEXPORT jdoubleArray JNICALL
Java_com_localmind_app_inference_LlamaCppEngine_nativeGenerateStream(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jstring jPrompt,
    jint maxTokens,
    jfloat temperature,
    jobject callback
) {
    auto* state = reinterpret_cast<EngineState*>(handle);
    jdouble result[5] = {2.0, 0.0, 0.0, 0.0, 0.0};
    auto make_result = [&]() {
        jdoubleArray arr = env->NewDoubleArray(5);
        env->SetDoubleArrayRegion(arr, 0, 5, result);
        return arr;
    };

    if (!state || !state->ctx || !state->vocab) {
        return make_result();
    }

    state->cancel_requested.store(false);
    llama_memory_clear(llama_get_memory(state->ctx), true);

    const std::string prompt = jstring_to_std(env, jPrompt);
    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onToken = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");

    int32_t n_prompt_est = static_cast<int32_t>(prompt.size()) + 16;
    std::vector<llama_token> tokens(n_prompt_est);
    int32_t n_prompt = llama_tokenize(
        state->vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        tokens.data(),
        n_prompt_est,
        true,
        true
    );
    if (n_prompt < 0) {
        tokens.resize(-n_prompt);
        n_prompt = llama_tokenize(
            state->vocab,
            prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            true,
            true
        );
    }
    if (n_prompt <= 0) {
        return make_result();
    }
    tokens.resize(n_prompt);

    const int max_prompt_allowed = std::max(64, state->n_ctx - 64);
    if (static_cast<int>(tokens.size()) > max_prompt_allowed) {
        tokens.erase(tokens.begin(), tokens.end() - max_prompt_allowed);
        n_prompt = static_cast<int32_t>(tokens.size());
    }

    const auto t_start = std::chrono::steady_clock::now();
    // Prefill prompt in chunks of 512
    const int batch_cap = 512;
    llama_batch batch = llama_batch_init(batch_cap, 0, 1);
    for (int offset = 0; offset < n_prompt; offset += batch_cap) {
        if (state->cancel_requested.load()) {
            llama_batch_free(batch);
            result[0] = 1.0;
            return make_result();
        }
        int chunk = std::min(batch_cap, n_prompt - offset);
        batch.n_tokens = chunk;
        for (int i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[offset + i];
            batch.pos[i] = offset + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (offset + i == n_prompt - 1);
        }
        if (llama_decode(state->ctx, batch) != 0) {
            llama_batch_free(batch);
            result[0] = 2.0;
            return make_result();
        }
    }
    const auto t_prefill_end = std::chrono::steady_clock::now();
    const double prefill_ms = std::max(1.0, std::chrono::duration<double, std::milli>(t_prefill_end - t_start).count());
    const double prompt_tps = (static_cast<double>(n_prompt) * 1000.0) / prefill_ms;

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler* sampler = llama_sampler_chain_init(sparams);
    if (temperature <= 0.01f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(42));
    }

    int cur_pos = n_prompt;
    int gen_count = 0;
    double ttft_ms = prefill_ms;
    std::string pending_utf8;
    bool cancelled = false;
    auto t_gen_start = std::chrono::steady_clock::now();

    for (int step = 0; step < maxTokens && cur_pos < state->n_ctx; ++step) {
        if (state->cancel_requested.load()) {
            cancelled = true;
            break;
        }
        llama_token next_tok = llama_sampler_sample(sampler, state->ctx, -1);
        if (llama_vocab_is_eog(state->vocab, next_tok)) {
            break;
        }
        llama_sampler_accept(sampler, next_tok);

        pending_utf8 += token_to_string(state->vocab, next_tok);
        const size_t safe_len = valid_utf8_prefix_len(pending_utf8);
        if (safe_len > 0) {
            if (gen_count == 0) {
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                t_gen_start = std::chrono::steady_clock::now();
            }
            emit_token(env, callback, onToken, pending_utf8.substr(0, safe_len));
            pending_utf8.erase(0, safe_len);
        }
        gen_count++;

        batch.n_tokens = 1;
        batch.token[0] = next_tok;
        batch.pos[0] = cur_pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = true;
        if (llama_decode(state->ctx, batch) != 0) {
            break;
        }
    }

    if (!pending_utf8.empty()) {
        size_t safe_len = valid_utf8_prefix_len(pending_utf8);
        if (safe_len > 0) emit_token(env, callback, onToken, pending_utf8.substr(0, safe_len));
    }

    const double gen_ms = std::max(1.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen_start).count());
    const double gen_tps = (static_cast<double>(gen_count) * 1000.0) / gen_ms;

    llama_sampler_free(sampler);
    llama_batch_free(batch);

    result[0] = cancelled ? 1.0 : 0.0;
    result[1] = ttft_ms;
    result[2] = prompt_tps;
    result[3] = gen_tps;
    result[4] = static_cast<double>(gen_count);
    return make_result();
}

JNIEXPORT void JNICALL
Java_com_localmind_app_inference_LlamaCppEngine_nativeCancelGeneration(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle
) {
    auto* state = reinterpret_cast<EngineState*>(handle);
    if (state) {
        state->cancel_requested.store(true);
    }
}

JNIEXPORT void JNICALL
Java_com_localmind_app_inference_LlamaCppEngine_nativeClearContext(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle
) {
    auto* state = reinterpret_cast<EngineState*>(handle);
    if (state && state->ctx) {
        llama_memory_clear(llama_get_memory(state->ctx), true);
    }
}

JNIEXPORT void JNICALL
Java_com_localmind_app_inference_LlamaCppEngine_nativeUnloadModel(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle
) {
    auto* state = reinterpret_cast<EngineState*>(handle);
    if (state) {
        state->cancel_requested.store(true);
        if (state->ctx) llama_free(state->ctx);
        if (state->model) llama_model_free(state->model);
        delete state;
    }
}

} // extern "C"

#pragma clang diagnostic pop
