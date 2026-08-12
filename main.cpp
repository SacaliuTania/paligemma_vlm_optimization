#define NV_TENSORRT_MAJOR 10
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <chrono>
#include <vector>
#include <cstring>
#include <cuda_runtime_api.h>

#include <NvInfer.h>
#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>

#include <immintrin.h>

using namespace nvinfer1;
using json = nlohmann::json;

cv::Mat displayImg;

class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

std::vector<std::string> wrapText(const std::string& text, int maxCharsPerLine) {
    std::vector<std::string> lines;
    std::istringstream words(text);
    std::string word, currentLine;
    while (words >> word) {
        if (currentLine.length() + word.length() + 1 > (size_t)maxCharsPerLine) {
            lines.push_back(currentLine);
            currentLine = word;
        } else {
            currentLine += (currentLine.empty() ? "" : " ") + word;
        }
    }
    if (!currentLine.empty()) lines.push_back(currentLine);
    return lines;
}

// Conversie simpla float32 -> float16
uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(float));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exponent = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = x & 0x7FFFFF;

    if (exponent <= 0) {
        return (uint16_t)sign;
    } else if (exponent >= 31) {
        return (uint16_t)(sign | 0x7C00);
    }
    return (uint16_t)(sign | (exponent << 10) | (mantissa >> 13));
}

int main() {

    // PREPROCESARE PREPROCESSING
    //cv::Mat img = cv::imread("D:\\facultate\\proiecte_bune\\segmentare_semantica\\leftImg8bit_trainvaltest\\leftImg8bit\\test\\bonn\\bonn_000041_000019_leftImg8bit.png");

    cv::Mat img = cv::imread("D:\\facultate\\proiecte_bune\\segmentare_semantica\\leftImg8bit_trainvaltest\\leftImg8bit\\test\\bonn\\bonn_000028_000019_leftImg8bit.png");
    std::cout << "Loaded img" << std::endl;

    if (img.empty()) {
        std::cout << "Could not load image" << std::endl;
        return -1;
    }

    cv::Mat imgForModel;
    cv::resize(img, imgForModel, cv::Size(224, 224));
    cv::cvtColor(imgForModel, imgForModel, cv::COLOR_BGR2RGB);

    int H = 224;
    int W = 224;

    //PREPROCESARE INITIALA = INITIAL PREPROCESSING
    // std::vector<float> blob(3 * H * W);
    // for (int r = 0; r < H; r++) {
    //     for (int c = 0; c < W; c++) {
    //         auto pixel = imgForModel.at<cv::Vec3b>(r, c);
    //         for (int ch = 0; ch < 3; ++ch) {
    //             blob[ch * H * W + r * W + c] = (pixel[ch] / 255.0f - 0.5f) / 0.5f;
    //         }
    //     }
    // }

    //SIMD PREPROCESSING
    std::vector<float> blob(3 * H * W);
    int total_pixels = H * W; // 224 * 224 = 50176
    const uint8_t* src_data = imgForModel.data;

    // Constante pentru vectorizare AVX2
    __m256 v_inv_255 = _mm256_set1_ps(1.0f / 255.0f);
    __m256 v_half    = _mm256_set1_ps(0.5f);
    __m256 v_two     = _mm256_set1_ps(2.0f); // înmulțirea cu 2.0 e mai rapidă decât împărțirea la 0.5

    int i = 0;
    // Procesăm câte 8 pixeli simultan în regim paralel (256-bit)
    for (; i <= total_pixels - 8; i += 8) {
        float r_val[8], g_val[8], b_val[8];
        for(int j = 0; j < 8; ++j) {
            r_val[j] = (float)src_data[(i + j) * 3 + 0];
            g_val[j] = (float)src_data[(i + j) * 3 + 1];
            b_val[j] = (float)src_data[(i + j) * 3 + 2];
        }

        __m256 vr = _mm256_loadu_ps(r_val);
        __m256 vg = _mm256_loadu_ps(g_val);
        __m256 vb = _mm256_loadu_ps(b_val);

        //formula ((val / 255.0) - 0.5) * 2.0 vecto
        vr = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(vr, v_inv_255), v_half), v_two);
        vg = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(vg, v_inv_255), v_half), v_two);
        vb = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(vb, v_inv_255), v_half), v_two);

        _mm256_storeu_ps(&blob[i], vr);
        _mm256_storeu_ps(&blob[total_pixels + i], vg);
        _mm256_storeu_ps(&blob[2 * total_pixels + i], vb);
    }


    for (; i < total_pixels; ++i) {
        blob[i]                    = (src_data[i * 3 + 0] / 255.0f - 0.5f) / 0.5f;
        blob[total_pixels + i]     = (src_data[i * 3 + 1] / 255.0f - 0.5f) / 0.5f;
        blob[2 * total_pixels + i] = (src_data[i * 3 + 2] / 255.0f - 0.5f) / 0.5f;
    }

    std::cout << "preproc done" << std::endl;

   //vision tensorrt
    std::vector<float> image_embeds_f32;
    int64_t num_image_tokens = 0;
    int64_t hidden_size = 0;

    {
        std::ifstream engineFile("D:/facultate/practica_lic/paligemma/vision.engine", std::ios::binary);
        if (!engineFile) {
            std::cout << "Nu am gasit vision.engine" << std::endl;
            return -1;
        }
        engineFile.seekg(0, std::ios::end);
        size_t engineSize = engineFile.tellg();
        engineFile.seekg(0, std::ios::beg);
        std::vector<char> engineData(engineSize);
        engineFile.read(engineData.data(), engineSize);

        IRuntime* runtime = createInferRuntime(gLogger);
        ICudaEngine* engine = runtime->deserializeCudaEngine(engineData.data(), engineSize);
        if (!engine) {
            std::cout << "Deserializare engine esuata" << std::endl;
            return -1;
        }
        IExecutionContext* context = engine->createExecutionContext();

        const char* inputName = "pixel_values";
        const char* outputName = "image_embeds";

        Dims4 inputDims{1, 3, H, W};
        context->setInputShape(inputName, inputDims);

        Dims outDims = context->getTensorShape(outputName);
        int64_t outCount = 1;
        for (int i = 0; i < outDims.nbDims; i++) outCount *= outDims.d[i];

        if (outDims.nbDims == 3) {
            num_image_tokens = outDims.d[1];
            hidden_size = outDims.d[2];
        }
        std::cout << "Vision output shape: [";
        for (int i = 0; i < outDims.nbDims; i++) std::cout << outDims.d[i] << (i < outDims.nbDims - 1 ? ", " : "");
        std::cout << "]" << std::endl;

        void* d_input;
        void* d_output;
        cudaMalloc(&d_input, blob.size() * sizeof(float));
        cudaMalloc(&d_output, outCount * sizeof(float));

        cudaMemcpy(d_input, blob.data(), blob.size() * sizeof(float), cudaMemcpyHostToDevice);

        context->setTensorAddress(inputName, d_input);
        context->setTensorAddress(outputName, d_output);

        cudaStream_t stream;
        cudaStreamCreate(&stream);
        bool ok = context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        if (!ok) {
            std::cout << "enqueueV3 a esuat pentru vision engine" << std::endl;
            return -1;
        }

        image_embeds_f32.resize(outCount);
        cudaMemcpy(image_embeds_f32.data(), d_output, outCount * sizeof(float), cudaMemcpyDeviceToHost);

        cudaFree(d_input);
        cudaFree(d_output);
        cudaStreamDestroy(stream);
        delete context;
        delete engine;
        delete runtime;

        std::cout << "Vision (TensorRT) inferenta terminata. num_image_tokens="
                  << num_image_tokens << " hidden_size=" << hidden_size << std::endl;
    }

    //language onnx

    size_t expected_embeds_count = 1 * num_image_tokens * hidden_size;
    if (image_embeds_f32.size() != expected_embeds_count) {
        std::cout << "Eroare: Dimensiunea embeddings-urilor nu corespunde! Asteptat: "
                  << expected_embeds_count << ", Primit: " << image_embeds_f32.size() << std::endl;
        return -1;
    }

    std::vector<uint16_t> image_embeds_f16(expected_embeds_count);
    for (size_t i = 0; i < expected_embeds_count; i++) {
        image_embeds_f16[i] = float_to_half(image_embeds_f32[i]);
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "paligemma");
    Ort::SessionOptions session_options;

    try {
        OrtCUDAProviderOptions cuda_options{};
        session_options.AppendExecutionProvider_CUDA(cuda_options);
        std::cout << "ONNX Runtime: folosim CUDA Execution Provider (GPU)" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "ONNX Runtime: CUDA EP indisponibil (" << e.what() << "), folosim CPU" << std::endl;
    }

    std::wstring model_path = L"D:/facultate/practica_lic/paligemma/language_onnx/paligemma_language.onnx";
    Ort::Session session(env, model_path.c_str(), session_options);

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // INCARCAREA VOCABULARULUI JSON
    std::ifstream vfile("D:/facultate/practica_lic/paligemma/vocab.json");
    if (!vfile.is_open()) {
        std::cout << "Nu am gasit vocab.json" << std::endl;
        return -1;
    }
    json vocab_json;
    vfile >> vocab_json;

    int max_id = 0;
    for (auto& [id_str, token] : vocab_json.items())
        max_id = std::max(max_id, std::stoi(id_str));

    std::vector<std::string> id_to_token(max_id + 1);
    for (auto& [id_str, token] : vocab_json.items())
        id_to_token[std::stoi(id_str)] = token.get<std::string>();

    const int64_t IMAGE_TOKEN_ID = 257152;
    const int64_t EOS_TOKEN_ID = 1;

    std::vector<int64_t> generated_ids(num_image_tokens, IMAGE_TOKEN_ID);
    std::vector<int64_t> prompt_suffix = {2, 21209, 659, 108};
    generated_ids.insert(generated_ids.end(), prompt_suffix.begin(), prompt_suffix.end());

    const size_t prompt_len = generated_ids.size();

    const char* input_names[] = {"input_ids", "image_embeds", "attention_mask"};
    const char* output_names[] = {"logits"};

    auto start = std::chrono::high_resolution_clock::now();

    int max_new_tokens = 30;
    for (int step = 0; step < max_new_tokens; step++) {
        int64_t seq_len = (int64_t)generated_ids.size();

        std::vector<int64_t> input_ids_shape = {1, seq_len};
        std::vector<int64_t> image_embeds_shape = {1, num_image_tokens, hidden_size};
        std::vector<int64_t> attn_mask_shape = {1, seq_len};
        std::vector<int64_t> attention_mask(seq_len, 1);

        Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info, generated_ids.data(), generated_ids.size(),
            input_ids_shape.data(), input_ids_shape.size());

        Ort::Value image_embeds_tensor = Ort::Value::CreateTensor(
            memory_info, image_embeds_f16.data(), image_embeds_f16.size() * sizeof(uint16_t),
            image_embeds_shape.data(), image_embeds_shape.size(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

        Ort::Value attn_mask_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info, attention_mask.data(), attention_mask.size(),
            attn_mask_shape.data(), attn_mask_shape.size());

        std::vector<Ort::Value> ort_inputs;
        ort_inputs.push_back(std::move(input_ids_tensor));
        ort_inputs.push_back(std::move(image_embeds_tensor));
        ort_inputs.push_back(std::move(attn_mask_tensor));

        std::vector<Ort::Value> ort_outputs;
        try {
            ort_outputs = session.Run(Ort::RunOptions{nullptr},
                                       input_names, ort_inputs.data(), ort_inputs.size(),
                                       output_names, 1);
        } catch (const std::exception& e) {
            std::cout << "Eroare la forward pass ONNX (step " << step << "): " << e.what() << std::endl;
            break;
        }

        float* logits_data = ort_outputs[0].GetTensorMutableData<float>();
        auto logits_shape = ort_outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        int64_t vocab_size = logits_shape[2];

        float* last_logits = logits_data + (seq_len - 1) * vocab_size;
        int64_t next_token = 0;
        float best = last_logits[0];
        for (int64_t v = 1; v < vocab_size; v++) {
            if (last_logits[v] > best) {
                best = last_logits[v];
                next_token = v;
            }
        }

        generated_ids.push_back(next_token);
        if (next_token == EOS_TOKEN_ID) break;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::string caption;
    for (size_t i = prompt_len; i < generated_ids.size(); i++) {
        int64_t id = generated_ids[i];
        if (id == EOS_TOKEN_ID) continue;
        std::string tok = id_to_token[id];
        if (tok.size() >= 3 &&
            (unsigned char)tok[0] == 0xE2 && (unsigned char)tok[1] == 0x96 && (unsigned char)tok[2] == 0x81) {
            caption += " " + tok.substr(3);
        } else {
            caption += tok;
        }
    }

    std::cout << "Caption generat: " << caption << std::endl;
    std::cout << "Timp inferenta: " << ms << " ms" << std::endl;

    // INITIAL POSRPROCESSING
    // cv::Mat resImg = img.clone();
    // cv::resize(resImg, displayImg, cv::Size(672, 672));
    //
    // std::vector<std::string> lines = wrapText(caption, 40);
    // int y = displayImg.rows - 20 - (int)(lines.size() - 1) * 30;
    //
    // for (const auto& line : lines) {
    //     cv::putText(displayImg, line, cv::Point(15, y),
    //                 cv::FONT_HERSHEY_COMPLEX, 0.7, cv::Scalar(135, 200, 154), 2, cv::LINE_8);
    //     y += 30;
    // }

    //SIMD POSTPROCESSING
    cv::Mat resImg = img.clone();
    cv::resize(resImg, displayImg, cv::Size(672, 672));

    //std::string caption;
    caption.reserve(256); // Pre-alocăm memorie pentru a evita realocările dinamice în buclă

    for (size_t i = prompt_len; i < generated_ids.size(); i++) {
        int64_t id = generated_ids[i];
        if (id == EOS_TOKEN_ID) continue;

        const std::string& tok = id_to_token[id];
        // Parsare optimizată pentru tokenii SentencePiece
        if (tok.size() >= 3 &&
            (uint8_t)tok[0] == 0xE2 && (uint8_t)tok[1] == 0x96 && (uint8_t)tok[2] == 0x81) {
            caption.push_back(' ');
            caption.append(tok, 3, std::string::npos);
            } else {
                caption.append(tok);
            }
    }

    std::cout << "Caption generat: " << caption << std::endl;
    std::cout << "Timp total inferenta + procesare: " << ms << " ms" << std::endl;

    std::vector<std::string> lines = wrapText(caption, 40);
    int line_height = 30;
    int y = displayImg.rows - 20 - (int)(lines.size() - 1) * line_height;

    for (const auto& line : lines) {
        cv::putText(displayImg, line, cv::Point(15, y),
                    cv::FONT_HERSHEY_COMPLEX, 0.7, cv::Scalar(0, 0, 0), 4, cv::LINE_8); // Contur negru
        cv::putText(displayImg, line, cv::Point(15, y),
                    cv::FONT_HERSHEY_COMPLEX, 0.7, cv::Scalar(135, 200, 154), 2, cv::LINE_8); // Text verde
        y += line_height;
    }

    cv::imshow("Captioning", displayImg);
    cv::waitKey(0);
    return 0;
}

