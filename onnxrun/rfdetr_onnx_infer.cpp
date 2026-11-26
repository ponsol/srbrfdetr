#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdlib>
#include <chrono>

namespace fs = std::filesystem;

const std::string MODEL_PATH = std::string(getenv("HOME")) +
    "/srbwork/srb-aimodel/detr/srb_runs-rf-juan5/onnx/rfdetr-medium.onnx";

//    "/srbwork/srb-aimodel/detr/srb_runs-rf_par_25_11_26/onnx/inference_model.onnx";
const float THRESHOLD = 0.5f;
const std::string OUT_DIR = "results";

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <input_dir>" << std::endl;
        return 1;
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "rfdetr");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);
    Ort::Session session(env, MODEL_PATH.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    std::string in_name = session.GetInputNameAllocated(0, alloc).get();
    std::string out0 = session.GetOutputNameAllocated(0, alloc).get();
    std::string out1 = session.GetOutputNameAllocated(1, alloc).get();
    std::vector<int64_t> in_shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    int H = in_shape[2];
    int W = in_shape[3];

    const char* in_names[] = { in_name.c_str() };
    const char* out_names[] = { out0.c_str(), out1.c_str() };

    std::cout << "Model input " << in_name << " " << W << "x" << H << std::endl;

    fs::create_directories(OUT_DIR);
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    const float mean[3] = { 0.485f, 0.456f, 0.406f };
    const float stdv[3] = { 0.229f, 0.224f, 0.225f };

    int i = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (const auto& entry : fs::directory_iterator(argv[1])) {
        std::string ext = entry.path().extension().string();
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg")
            continue;

        if (i % 10 == 0)
            t0 = std::chrono::steady_clock::now();

        cv::Mat img = cv::imread(entry.path().string());
        if (img.empty())
            continue;

        cv::Mat rgb;
        cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
        cv::resize(rgb, rgb, cv::Size(W, H));
        rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);

        std::vector<float> input(3 * H * W);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                cv::Vec3f p = rgb.at<cv::Vec3f>(y, x);
                for (int c = 0; c < 3; c++)
                    input[c * H * W + y * W + x] = (p[c] - mean[c]) / stdv[c];
            }
        }

        std::vector<int64_t> shape = { 1, 3, H, W };
        Ort::Value tensor = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), shape.data(), shape.size());

        auto outputs = session.Run(Ort::RunOptions{ nullptr }, in_names, &tensor, 1, out_names, 2);

        int bi = 0;
        int li = 1;
        if (outputs[0].GetTensorTypeAndShapeInfo().GetShape()[2] != 4) {
            bi = 1;
            li = 0;
        }

        float* boxes = outputs[bi].GetTensorMutableData<float>();
        float* logits = outputs[li].GetTensorMutableData<float>();
        std::vector<int64_t> lshape = outputs[li].GetTensorTypeAndShapeInfo().GetShape();
        int nq = lshape[1];
        int nc = lshape[2];

        std::cout << entry.path().filename().string() << std::endl;

        for (int q = 0; q < nq; q++) {
            int best = 0;
            float score = 0.0f;
            for (int c = 0; c < nc; c++) {
                float s = sigmoid(logits[q * nc + c]);
                if (s > score) {
                    score = s;
                    best = c;
                }
            }
            if (score < THRESHOLD)
                continue;

            float cx = boxes[q * 4 + 0] * img.cols;
            float cy = boxes[q * 4 + 1] * img.rows;
            float bw = boxes[q * 4 + 2] * img.cols;
            float bh = boxes[q * 4 + 3] * img.rows;
            int x1 = cx - bw / 2;
            int y1 = cy - bh / 2;
            int x2 = cx + bw / 2;
            int y2 = cy + bh / 2;

            std::cout << "  class " << best << " score " << score
                      << " box " << x1 << " " << y1 << " " << x2 << " " << y2 << std::endl;

            cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
            cv::putText(img, std::to_string(best) + " " + std::to_string(score).substr(0, 4),
                        cv::Point(x1, y1 - 4), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }

        cv::imwrite(OUT_DIR + "/" + entry.path().filename().string(), img);

        if (i % 10 == 9) {
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << std::endl << "Images " << i - 9 << "-" << i << ": total " << ms
                      << " ms, avg " << ms / 10 << " ms" << std::endl << std::endl;
        }

        i++;
    }

    return 0;
}
