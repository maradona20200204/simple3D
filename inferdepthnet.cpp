// C++17 ONNX-based implementation. The Python .pth path and CUDA provider
// require separate validation before claiming complete parity.
// Build from this directory in PowerShell with the installed MinGW toolchain:
// g++ .\inferdepthnet.cpp -o .\inferdepthnet.exe -std=c++17 -O2 -lopencv_imgcodecs455 -lopencv_imgproc455 -lopencv_core455 -lonnxruntime -l:onnxruntime.dll
// At runtime, use ONNX Runtime DLLs matching the headers used for this build.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#if defined(_WIN32) && defined(__MINGW32__) && !defined(_stdcall)
#define _stdcall __stdcall
#endif
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>
#include <cstdint>
#include "Simplify.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Options {
    std::string pathstr;
    int epoch = -1, resolution = -1;
    double camera_ray_depth = 0.05;
    bool usingbrnet = true, showmask = false, onnx = false, onnxcpu = false;
    bool onnxcuda = false, skip_generated_files = true;
    std::string output;
};
struct Entry {
    fs::path path;
    std::vector<std::string> mesh_types{"glb"};
    double reduce = 0;
    bool bilateral = true;
    bool watertight = true;
};
struct ScanResult {
    size_t files = 0, valid_images = 0;
    std::map<std::string, size_t> suffix_counts;
    std::vector<Entry> unique;
};
static void print_banner() {
    const std::map<char, std::array<std::string,7>> font = {
        {'S',{"#####","#....","#....","#####","....#","....#","#####"}},
        {'I',{"#####","..#..","..#..","..#..","..#..","..#..","#####"}},
        {'M',{"#...#","##.##","#.#.#","#...#","#...#","#...#","#...#"}},
        {'P',{"####.","#...#","#...#","####.","#....","#....","#...."}},
        {'L',{"#....","#....","#....","#....","#....","#....","#####"}},
        {'E',{"#####","#....","#....","####.","#....","#....","#####"}},
        {'3',{"#####","....#","....#",".####","....#","....#","#####"}},
        {'D',{"####.","#...#","#...#","#...#","#...#","#...#","####."}}
    };
    const std::string word = "SIMPLE3D";
    const size_t width = word.size() * 7 + 3;
    std::vector<std::string> canvas(9, std::string(width, ' '));
    for (size_t i = 0; i < word.size(); ++i)
        for (int row = 0; row < 7; ++row)
            for (int col = 0; col < 5; ++col)
                if (font.at(word[i])[row][col] == '#') {
                    size_t x = i * 7 + col;
                    canvas[row + 2][x + 3] = '/';
                    canvas[row][x] = '#';
                }
    for (auto& row : canvas) {
        auto end = row.find_last_not_of(' ');
        std::cout << (end == std::string::npos ? "" : row.substr(0,end+1)) << '\n';
    }
    std::cout << "            DEPTH  /  MESH  /  SIMPLE3D\n\n";
}
static std::string trim(std::string s) {
    auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}
static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out; std::stringstream stream(s); std::string part;
    while (std::getline(stream, part, sep)) out.push_back(part);
    return out;
}
static int integer(const std::string& text, const std::string& field) {
    size_t pos = 0; int value;
    try { value = std::stoi(text, &pos); }
    catch (...) { throw std::runtime_error(field + " must be an integer"); }
    if (pos != text.size()) throw std::runtime_error(field + " must be an integer");
    return value;
}
static Entry parse_entry(std::string raw) {
    Entry entry;
    raw = trim(raw);
    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"')
        raw = raw.substr(1, raw.size() - 2);
    if (!raw.empty() && raw.back() == ']' && raw.find('[') != std::string::npos) {
        auto bracket = raw.rfind('[');
        auto opt = raw.substr(bracket + 1, raw.size() - bracket - 2);
        raw.resize(bracket);
        std::set<std::string> seen;
        for (auto part : split(opt, '|')) {
            part = trim(part);
            std::transform(part.begin(), part.end(), part.begin(), ::tolower);
            std::string kind;
            if (part == "bilateral" || part == "nonbilateral") {
                kind = "bilateral"; entry.bilateral = part == "bilateral";
            } else if (part == "watertight" || part == "nonwatertight") {
                kind = "watertight"; entry.watertight = part == "watertight";
            } else if (part == "glb" || part == "stl" || part == "obj" ||
                       part.find(';') != std::string::npos) {
                kind = "mesh_types"; entry.mesh_types.clear();
                for (auto mesh : split(part, ';')) {
                    mesh = trim(mesh);
                    if (mesh != "glb" && mesh != "stl" && mesh != "obj")
                        throw std::runtime_error("invalid mesh type");
                    if (std::find(entry.mesh_types.begin(), entry.mesh_types.end(), mesh) == entry.mesh_types.end())
                        entry.mesh_types.push_back(mesh);
                }
            } else {
                kind = "reduce";
                if (!part.empty() && part.back() == '%') part.pop_back();
                size_t pos = 0;
                try { entry.reduce = std::stod(part, &pos); }
                catch (...) { throw std::runtime_error("invalid reduce percentage"); }
                if (pos != part.size() || !std::isfinite(entry.reduce) ||
                    entry.reduce < 0 || entry.reduce >= 100)
                    throw std::runtime_error("reduce must be in [0, 100)");
            }
            if (!seen.insert(kind).second) throw std::runtime_error("duplicate " + kind);
        }
    }
    if (raw.empty()) throw std::runtime_error("input path is empty");
    entry.path = fs::u8path(raw);
    return entry;
}
static void parse_json(Options& opts, const fs::path& filename) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("cannot read JSON configuration: " + filename.string());
    json j;
    try { file >> j; } catch (const std::exception& e) {
        throw std::runtime_error(std::string("invalid JSON: ") + e.what());
    }
    if (!j.is_object()) throw std::runtime_error("JSON configuration must be an object");
    static const std::set<std::string> allowed = {
        "pathstr","epoch","resolution","usingbrnet","showmask","onnx",
        "onnxcpu","onnxcuda","skip_generated_files","output","camera_ray_depth"};
    for (auto it = j.begin(); it != j.end(); ++it)
        if (it.key() == "solidify_thickness")
            throw std::runtime_error("solidify_thickness was replaced by camera_ray_depth");
    for (auto it = j.begin(); it != j.end(); ++it)
        if (!allowed.count(it.key())) throw std::runtime_error("unknown JSON field: " + it.key());
    if (!j.contains("pathstr") || !j["pathstr"].is_string() ||
        trim(j["pathstr"].get<std::string>()).empty())
        throw std::runtime_error("JSON configuration requires a nonempty 'pathstr' string");
    opts.pathstr = j["pathstr"].get<std::string>();
    for (const auto& [name, dest] : std::vector<std::pair<std::string,int*>>{
            {"epoch",&opts.epoch},{"resolution",&opts.resolution}}) {
        if (j.contains(name)) {
            if (!j[name].is_number_integer()) throw std::runtime_error(name + " must be an integer");
            *dest = j[name].get<int>();
        }
    }
    for (const auto& [name, dest] : std::vector<std::pair<std::string,bool*>>{
            {"usingbrnet",&opts.usingbrnet},{"showmask",&opts.showmask},
            {"onnx",&opts.onnx},{"onnxcpu",&opts.onnxcpu},{"onnxcuda",&opts.onnxcuda},
            {"skip_generated_files",&opts.skip_generated_files}}) {
        if (j.contains(name)) {
            if (!j[name].is_boolean()) throw std::runtime_error(name + " must be true or false");
            *dest = j[name].get<bool>();
        }
    }
    if (j.contains("output") && !j["output"].is_null()) {
        if (!j["output"].is_string()) throw std::runtime_error("output must be a path string or null");
        opts.output = j["output"].get<std::string>();
    }
    if (j.contains("camera_ray_depth")) {
        if (!j["camera_ray_depth"].is_number())
            throw std::runtime_error("camera_ray_depth must be a positive finite number");
        opts.camera_ray_depth = j["camera_ray_depth"].get<double>();
        if (!std::isfinite(opts.camera_ray_depth) || opts.camera_ray_depth <= 0)
            throw std::runtime_error("camera_ray_depth must be a positive finite number");
    }
}
static Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + a);
            return argv[i];
        };
        if (a == "--epoch") o.epoch = integer(value(), a);
        else if (a == "--resolution") o.resolution = integer(value(), a);
        else if (a == "--usingbrnet") o.usingbrnet = true;
        else if (a == "--showmask") o.showmask = true;
        else if (a == "--onnx") o.onnx = true;
        else if (a == "--onnxcpu") o.onnxcpu = true;
        else if (a == "--onnxcuda") o.onnxcuda = true;
        else if (a == "--skip-generated-files") o.skip_generated_files = true;
        else if (a == "--no-skip-generated-files") o.skip_generated_files = false;
        else if (a == "-o" || a == "--output") o.output = value();
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: inferdepthnet IMAGE_OR_JSON [--epoch N] [--resolution -1|256|512|1024]"
                         " [--showmask] [--onnx|--onnxcpu|--onnxcuda]"
                         " [--no-skip-generated-files] [-o DIRECTORY]\n";
            std::exit(0);
        } else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown argument: " + a);
        else if (o.pathstr.empty()) o.pathstr = a;
        else throw std::runtime_error("unexpected argument: " + a);
    }
    if (o.pathstr.empty()) throw std::runtime_error("missing image path or JSON filename");
    if (o.pathstr.size() >= 5 && o.pathstr.substr(o.pathstr.size()-5) == ".json")
        parse_json(o, fs::u8path(o.pathstr));
    if (o.epoch != -1 && o.epoch < 1) throw std::runtime_error("epoch must be -1 or positive");
    if (o.resolution != -1 && o.resolution != 256 &&
        o.resolution != 512 && o.resolution != 1024)
        throw std::runtime_error("resolution must be -1, 256, 512, or 1024");
    if (int(o.onnx) + int(o.onnxcpu) + int(o.onnxcuda) > 1)
        throw std::runtime_error("onnx, onnxcpu, and onnxcuda cannot be enabled together");
    return o;
}
static ScanResult collect(const Options& o) {
    static const std::set<std::string> ext = {
        ".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"};
    ScanResult result;
    std::set<std::string> seen;
    for (auto raw : split(o.pathstr, '#')) {
        Entry e;
        try { e = parse_entry(raw); } catch (...) { continue; }
        std::vector<fs::path> paths;
        if (fs::is_regular_file(e.path)) paths.push_back(e.path);
        else if (fs::is_directory(e.path))
            for (const auto& item : fs::recursive_directory_iterator(e.path))
                if (item.is_regular_file()) paths.push_back(item.path());
        std::sort(paths.begin(), paths.end());
        for (const auto& path : paths) {
            ++result.files;
            std::string suffix = path.extension().string();
            std::transform(suffix.begin(), suffix.end(), suffix.begin(), ::tolower);
            if (!ext.count(suffix)) continue;
            auto name = path.filename().string();
            if (o.skip_generated_files &&
                (name.find(".inferred.jpg") != std::string::npos ||
                 name.find(".inferred.mask.png") != std::string::npos)) continue;
            if (cv::imread(path.string(), cv::IMREAD_COLOR).empty()) continue;
            ++result.valid_images;
            ++result.suffix_counts[suffix];
            auto key = fs::absolute(path).string();
            for (auto& type : e.mesh_types) key += "|" + type;
            key += "|" + std::to_string(e.reduce) + "|" + std::to_string(e.bilateral);
            if (seen.insert(key).second) { e.path = path; result.unique.push_back(e); }
        }
    }
    return result;
}
static void print_input_summary(const ScanResult& scan) {
    std::cout << "Files scanned: " << scan.files
              << " | valid images: " << scan.valid_images
              << " | unique image/config entries: " << scan.unique.size() << "\n";
    std::cout << "Statistics of valid images\n"
              << std::left << std::setw(12) << "Suffix" << ' '
              << std::right << std::setw(10) << "COUNT(1)" << "\n"
              << "------------ ----------\n";
    for (const auto& [suffix, count] : scan.suffix_counts)
        std::cout << std::left << std::setw(12) << suffix << ' '
                  << std::right << std::setw(10) << count << "\n";
    std::cout << '\n';
}

// ONNX models were exported from the same networks used by the Python path.
// Tensor layout is NCHW, with RGB channels and batch size one.
struct Prediction {
    std::vector<float> mask, depth, foreground;
    int size = 0;
    bool cuda = false;
};
static int choose_resolution(const cv::Mat& rgb, int requested) {
    if (requested != -1) return requested;
    const int longest = std::max(rgb.rows, rgb.cols);
    int best = 256;
    for (int size : {512, 1024})
        if (std::abs(size - longest) < std::abs(best - longest)) best = size;
    return best;
}
struct ResampleWeights {
    std::vector<int> starts, counts;
    std::vector<std::vector<int32_t>> weights;
};
static ResampleWeights resample_weights(int source,int target,bool bicubic) {
    ResampleWeights result;
    const double scale=double(source)/target;
    const double filter_scale=std::max(scale,1.0);
    const double support=(bicubic?2.0:1.0)*filter_scale;
    for(int i=0;i<target;++i) {
        double center=(i+0.5)*scale;
        int first=std::max(0,int(center-support+0.5));
        int last=std::min(source,int(center+support+0.5));
        std::vector<double> weights;
        double sum=0;
        for(int j=first;j<last;++j) {
            double x=std::abs((j-center+0.5)/filter_scale);
            double w;
            if(!bicubic)w=x<1?1-x:0;
            else if(x<1)w=((1.5*x-2.5)*x*x+1);
            else if(x<2)w=((-0.5*x+2.5)*x-4)*x+2;
            else w=0;
            weights.push_back(w);sum+=w;
        }
        result.starts.push_back(first);
        result.counts.push_back(last-first);
        std::vector<int32_t> fixed;
        for(double w:weights) {
            double value=(sum? w/sum:0)*(1<<22);
            fixed.push_back(int32_t(value<0?value-0.5:value+0.5));
        }
        result.weights.push_back(std::move(fixed));
    }
    return result;
}
static cv::Mat pillow_resize(const cv::Mat& rgb,int width,int height,bool bicubic) {
    if(rgb.cols==width&&rgb.rows==height)return rgb.clone();
    cv::Mat horizontal=rgb;
    if(rgb.cols!=width) {
        auto coeff=resample_weights(rgb.cols,width,bicubic);
        horizontal.create(rgb.rows,width,CV_8UC3);
        for(int y=0;y<rgb.rows;++y)for(int x=0;x<width;++x)
            for(int c=0;c<3;++c) {
                int64_t sum=1<<21;
                for(int j=0;j<coeff.counts[x];++j)
                    sum+=int(rgb.at<cv::Vec3b>(y,coeff.starts[x]+j)[c])
                         *int64_t(coeff.weights[x][j]);
                horizontal.at<cv::Vec3b>(y,x)[c]=uchar(std::clamp<int64_t>(sum>>22,0,255));
            }
    }
    if(rgb.rows==height)return horizontal.clone();
    auto coeff=resample_weights(rgb.rows,height,bicubic);
    cv::Mat result(height,width,CV_8UC3);
    for(int y=0;y<height;++y)for(int x=0;x<width;++x)
        for(int c=0;c<3;++c) {
            int64_t sum=1<<21;
            for(int j=0;j<coeff.counts[y];++j)
                sum+=int(horizontal.at<cv::Vec3b>(coeff.starts[y]+j,x)[c])
                     *int64_t(coeff.weights[y][j]);
            result.at<cv::Vec3b>(y,x)[c]=uchar(std::clamp<int64_t>(sum>>22,0,255));
        }
    return result;
}
static std::vector<float> nchw(const cv::Mat& rgb, bool normalized) {
    const size_t plane = size_t(rgb.rows) * rgb.cols;
    std::vector<float> tensor(plane * 3);
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stddev[3] = {0.229f, 0.224f, 0.225f};
    for (int y = 0; y < rgb.rows; ++y)
        for (int x = 0; x < rgb.cols; ++x) {
            const auto color = rgb.at<cv::Vec3b>(y, x);
            const size_t pixel = size_t(y) * rgb.cols + x;
            for (int c = 0; c < 3; ++c) {
                float v = float(color[c]) / 255.0f;
                tensor[size_t(c) * plane + pixel] =
                    normalized ? (v - mean[c]) / stddev[c] : v;
            }
        }
    return tensor;
}
static std::vector<float> resize_plane(const std::vector<float>& src,
                                       int source, int target, int interpolation) {
    cv::Mat in(source, source, CV_32F, const_cast<float*>(src.data()));
    cv::Mat out;
    cv::resize(in, out, cv::Size(target, target), 0, 0, interpolation);
    return std::vector<float>(out.ptr<float>(), out.ptr<float>() + size_t(target) * target);
}
class OnnxModels {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "simple3d"};
    Ort::SessionOptions settings;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::map<std::string, std::unique_ptr<Ort::Session>> sessions;
    fs::path folder;
public:
    bool cuda = false;
    explicit OnnxModels(fs::path root, bool force_cpu, bool force_cuda) : folder(std::move(root)) {
        auto providers = Ort::GetAvailableProviders();
        const bool available =
            std::find(providers.begin(), providers.end(),"CUDAExecutionProvider") != providers.end();
        if (force_cuda && !available)
            throw std::runtime_error("onnxcuda requires an available CUDAExecutionProvider");
        bool try_cuda = !force_cpu && available;
        if (try_cuda) {
            OrtCUDAProviderOptions opts{};
            try {
                settings.AppendExecutionProvider_CUDA(opts);
                cuda = true;
            } catch (const Ort::Exception& e) {
                if (force_cuda) throw;
                std::cout << "CUDA provider unavailable; using CPU: " << e.what() << std::endl;
            }
        }
        settings.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        std::cout << "ONNX provider: "
                  << (cuda ? "CUDAExecutionProvider" : "CPUExecutionProvider")
                  << std::endl;
    }
    Ort::Session& session(const std::string& name) {
        auto it = sessions.find(name);
        if (it == sessions.end()) {
            const auto path = folder / name;
            if (!fs::is_regular_file(path))
                throw std::runtime_error("missing ONNX model: " + path.string());
            std::cout << "Loading ONNX model: " << path.string() << std::endl;
            auto session = std::make_unique<Ort::Session>(env, path.native().c_str(), settings);
            it = sessions.emplace(name, std::move(session)).first;
            std::cout << "Loaded ONNX: " << path.string()
                      << " | provider=" << (cuda ? "CUDAExecutionProvider" : "CPUExecutionProvider")
                      << std::endl;
        }
        return *it->second;
    }
    std::vector<std::vector<float>> run(
        const std::string& name,
        const std::vector<std::pair<std::string,std::pair<std::vector<float>,std::vector<int64_t>>>>& inputs,
        const std::vector<std::string>& output_names) {
        auto& s = session(name);
        std::vector<Ort::Value> tensors;
        std::vector<const char*> names, outputs;
        tensors.reserve(inputs.size());
        for (const auto& input : inputs) {
            names.push_back(input.first.c_str());
            auto& values = input.second.first;
            auto& dims = input.second.second;
            tensors.push_back(Ort::Value::CreateTensor<float>(
                memory, const_cast<float*>(values.data()), values.size(),
                dims.data(), dims.size()));
        }
        for (auto& name : output_names) outputs.push_back(name.c_str());
        auto values = s.Run(Ort::RunOptions{nullptr}, names.data(), tensors.data(),
                            tensors.size(), outputs.data(), outputs.size());
        std::vector<std::vector<float>> result;
        for (auto& value : values) {
            auto info = value.GetTensorTypeAndShapeInfo();
            const size_t count = info.GetElementCount();
            const float* data = value.GetTensorData<float>();
            result.emplace_back(data, data + count);
        }
        return result;
    }
};
static Prediction predict_onnx(OnnxModels& models, const cv::Mat& original,
                               int size, int epoch, bool usingbrnet) {
    cv::Mat rgb=pillow_resize(original,size,size,true);
    cv::Mat depth_input=pillow_resize(rgb,518,518,true);
    auto depth_pixels = nchw(depth_input, true);
    std::cout << "Inference 1/3: depth backbone..." << std::endl;
    auto feature = models.run("depth_anything_v2_small.onnx",
        {{"pixel_values",{std::move(depth_pixels),{1,3,518,518}}}}, {"depth_feature"})[0];
    feature = resize_plane(feature, 518, size, cv::INTER_CUBIC);
    auto rgb_pixels = nchw(rgb, false);
    std::cout << "Inference 2/3: depth correction..." << std::endl;
    auto outputs = models.run("correction_pretrained_small_epoch" + std::to_string(epoch) + ".onnx",
        {{"rgb",{std::move(rgb_pixels),{1,3,size,size}}},
         {"depth_feature",{std::move(feature),{1,1,size,size}}}},
        {"mask_probability","depth"});
    Prediction result;
    result.mask = std::move(outputs[0]);
    result.depth = std::move(outputs[1]);
    result.size = size;
    result.cuda = models.cuda;
    if (usingbrnet) {
        cv::Mat brnet=pillow_resize(original,1024,1024,false);
        auto pixels = nchw(brnet, true);
        std::cout << "Inference 3/3: BiRefNet foreground..." << std::endl;
        auto foreground = models.run("birefnet_lite.onnx",
            {{"pixel_values",{std::move(pixels),{1,3,1024,1024}}}},
            {"mask_probability"})[0];
        int current = 1024;
        while (current > size) {
            std::vector<float> pooled(size_t(current/2) * (current/2));
            for (int y = 0; y < current/2; ++y)
                for (int x = 0; x < current/2; ++x) {
                    size_t a = size_t(2*y)*current + 2*x;
                    pooled[size_t(y)*(current/2)+x] =
                        (foreground[a]+foreground[a+1]+foreground[a+current]+foreground[a+current+1])*0.25f;
                }
            foreground.swap(pooled);
            current /= 2;
        }
        result.foreground = std::move(foreground);
    }
    std::cout << "Inference complete." << std::endl;
    return result;
}
struct Vertex {
    cv::Vec3d p;
    cv::Vec4b color{255,255,255,255};
};
struct Face { int a,b,c; };
struct Mesh { std::vector<Vertex> vertices; std::vector<Face> faces; };
static double median(std::vector<double> values) {
    if (values.empty()) return 0;
    auto middle = values.begin() + values.size()/2;
    std::nth_element(values.begin(), middle, values.end());
    double result = *middle;
    if (values.size()%2 == 0) {
        std::nth_element(values.begin(), middle-1, values.end());
        result = (result + *(middle-1))*0.5;
    }
    return result;
}
static double distance(const cv::Vec3d& a, const cv::Vec3d& b) {
    return cv::norm(a-b);
}
static Mesh back_project(const Prediction& pred, bool usingbrnet) {
    const int n = pred.size;
    const double focal = n / (2 * std::tan(CV_PI/6));
    const double principal = (n-1)*0.5;
    std::vector<int> ids(size_t(n)*n, -1);
    Mesh mesh;
    std::vector<cv::Vec3d> points(size_t(n)*n);
    const auto& probability = usingbrnet ? pred.foreground : pred.mask;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            size_t pixel = size_t(y)*n+x;
            float z = pred.depth[pixel];
            if (probability[pixel] < 0.5f || !std::isfinite(z) || z <= 0) continue;
            cv::Vec3d direction((x-principal)/focal, -(y-principal)/focal, -1);
            direction /= cv::norm(direction);
            points[pixel] = cv::Vec3d(0,0,4) + z*direction;
            ids[pixel] = int(mesh.vertices.size());
            mesh.vertices.push_back({points[pixel]});
        }
    if (mesh.vertices.size() < 3) throw std::runtime_error("insufficient foreground");
    for (int y = 0; y < n-1; ++y)
        for (int x = 0; x < n-1; ++x) {
            int a = y*n+x, b=a+1, c=a+n+1, d=a+n;
            std::array<int,4> quad{a,b,c,d};
            std::vector<int> present;
            for (int pixel : quad) if (ids[pixel] >= 0) present.push_back(pixel);
            auto face = [&](int i,int j,int k) {
                mesh.faces.push_back({ids[i],ids[j],ids[k]});
            };
            if (present.size() == 3) face(present[0],present[1],present[2]);
            if (present.size() == 4) {
                if (distance(points[a],points[c]) <= distance(points[b],points[d])) {
                    face(a,b,c); face(a,c,d);
                } else {
                    face(a,b,d); face(b,c,d);
                }
            }
        }
    return mesh;
}
static void compact_mesh(Mesh& mesh) {
    std::vector<int> ids(mesh.vertices.size(), -1);
    for (auto& f : mesh.faces)
        for (int index : {f.a,f.b,f.c}) ids[index] = 0;
    std::vector<Vertex> compact;
    for (size_t i=0; i<ids.size(); ++i)
        if (ids[i] == 0) {
            ids[i] = int(compact.size());
            compact.push_back(mesh.vertices[i]);
        }
    for (auto& f : mesh.faces) {
        f.a=ids[f.a]; f.b=ids[f.b]; f.c=ids[f.c];
    }
    mesh.vertices.swap(compact);
}
static std::pair<size_t,double> remove_discontinuity(Mesh& mesh, double limit=-1) {
    if (mesh.faces.empty()) return {0,limit};
    if (limit < 0) {
        std::set<std::pair<int,int>> edges;
        for (auto f : mesh.faces) {
            for (auto e : {std::pair{f.a,f.b},std::pair{f.b,f.c},std::pair{f.c,f.a}}) {
                if (e.first>e.second) std::swap(e.first,e.second);
                edges.insert(e);
            }
        }
        std::vector<double> lengths;
        lengths.reserve(edges.size());
        for (auto [a,b] : edges)
            lengths.push_back(distance(mesh.vertices[a].p,mesh.vertices[b].p));
        limit = 8*median(std::move(lengths));
    }
    size_t before=mesh.faces.size();
    auto too_long = [&](Face f) {
        const auto& a=mesh.vertices[f.a].p;
        const auto& b=mesh.vertices[f.b].p;
        const auto& c=mesh.vertices[f.c].p;
        return !std::isfinite(distance(a,b)) || distance(a,b)>limit ||
               !std::isfinite(distance(b,c)) || distance(b,c)>limit ||
               !std::isfinite(distance(c,a)) || distance(c,a)>limit;
    };
    mesh.faces.erase(std::remove_if(mesh.faces.begin(),mesh.faces.end(),too_long),mesh.faces.end());
    return {before-mesh.faces.size(),limit};
}
static void bilateral_smooth(Mesh& mesh) {
    std::map<std::pair<int,int>,int> counts;
    for (auto f : mesh.faces)
        for (auto e : {std::pair{f.a,f.b},std::pair{f.b,f.c},std::pair{f.c,f.a}}) {
            if (e.first>e.second) std::swap(e.first,e.second);
            ++counts[e];
        }
    std::vector<bool> boundary(mesh.vertices.size(),false);
    std::vector<double> lengths;
    for (auto [e,count] : counts) {
        lengths.push_back(distance(mesh.vertices[e.first].p,mesh.vertices[e.second].p));
        if (count == 1) boundary[e.first]=boundary[e.second]=true;
    }
    const double spatial = std::max(2*median(std::move(lengths)),1e-8);
    for (int iteration=0; iteration<2; ++iteration) {
        std::vector<cv::Vec3d> normals(mesh.vertices.size(),cv::Vec3d(0,0,0));
        for (auto f : mesh.faces) {
            auto normal = (mesh.vertices[f.b].p-mesh.vertices[f.a].p)
                         .cross(mesh.vertices[f.c].p-mesh.vertices[f.a].p);
            for (int i : {f.a,f.b,f.c}) normals[i]+=normal;
        }
        for (auto& n : normals) { double l=cv::norm(n); if (l>0) n/=l; }
        std::vector<double> heights;
        for (auto [e,count] : counts) {
            auto d=mesh.vertices[e.second].p-mesh.vertices[e.first].p;
            heights.push_back(std::abs(d.dot(normals[e.first])));
            heights.push_back(std::abs(d.dot(normals[e.second])));
        }
        double sigma=std::max(2*median(std::move(heights)),0.05*spatial);
        std::vector<double> numerator(mesh.vertices.size()),denominator(mesh.vertices.size());
        for (auto [e,count] : counts)
            for (auto [source,target] : {e,std::pair{e.second,e.first}}) {
                auto d=mesh.vertices[target].p-mesh.vertices[source].p;
                double h=d.dot(normals[source]);
                double w=std::exp(-d.dot(d)/(2*spatial*spatial)-h*h/(2*sigma*sigma));
                numerator[source]+=w*h; denominator[source]+=w;
            }
        for (size_t i=0;i<mesh.vertices.size();++i)
            if (!boundary[i])
                mesh.vertices[i].p += (numerator[i]/std::max(denominator[i],1e-12))*normals[i];
    }
}
static size_t fit_boundary_to_brnet_contour(Mesh& mesh, const Prediction& pred) {
    const int n=pred.size;
    std::map<std::pair<int,int>,int> counts;
    for (auto f : mesh.faces)
        for (auto e : {std::pair{f.a,f.b},std::pair{f.b,f.c},std::pair{f.c,f.a}}) {
            if(e.first>e.second)std::swap(e.first,e.second);
            ++counts[e];
        }
    std::set<int> boundary;
    for(auto [edge,count]:counts)if(count==1) {
        boundary.insert(edge.first);boundary.insert(edge.second);
    }
    std::vector<cv::Point2f> contour;
    auto prob=[&](int y,int x){return pred.foreground[size_t(y)*n+x];};
    for(int y=0;y<n-1;++y)for(int x=0;x<n-1;++x) {
        float p[4]={prob(y,x),prob(y,x+1),prob(y+1,x+1),prob(y+1,x)};
        cv::Point2f q[4]={{float(x),float(y)},{float(x+1),float(y)},
                          {float(x+1),float(y+1)},{float(x),float(y+1)}};
        for(int e=0;e<4;++e) {
            int j=(e+1)%4;
            if((p[e]>=0.5f)!=(p[j]>=0.5f)) {
                float t=(0.5f-p[e])/(p[j]-p[e]);
                contour.push_back(q[e]+t*(q[j]-q[e]));
            }
        }
    }
    if(contour.empty())return 0;
    std::map<std::pair<int,int>,std::vector<int>> cells;
    for(size_t i=0;i<contour.size();++i)
        cells[{int(std::floor(contour[i].x)),int(std::floor(contour[i].y))}]
            .push_back(int(i));
    std::vector<cv::Point2f> pixels;
    for(int y=0;y<n;++y)for(int x=0;x<n;++x) {
        size_t pixel=size_t(y)*n+x;
        if(pred.foreground[pixel]>=0.5f && std::isfinite(pred.depth[pixel]) &&
           pred.depth[pixel]>0)pixels.emplace_back(float(x),float(y));
    }
    if(pixels.size()!=mesh.vertices.size())
        throw std::runtime_error("mesh vertices no longer match valid pixels");
    const double focal=n/(2*std::tan(CV_PI/6)),principal=(n-1)*0.5;
    size_t moved=0;
    for(int id:boundary) {
        int cx=int(std::floor(pixels[id].x)),cy=int(std::floor(pixels[id].y));
        int nearest=-1;float best=2.25f;
        for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx) {
            auto it=cells.find({cx+dx,cy+dy});
            if(it==cells.end())continue;
            for(int index:it->second) {
                float xx=contour[index].x-pixels[id].x;
                float yy=contour[index].y-pixels[id].y;
                float squared=xx*xx+yy*yy;
                if(squared<=best){best=squared;nearest=index;}
            }
        }
        if(nearest<0)continue;
        auto xy=contour[nearest];
        cv::Vec3d direction((xy.x-principal)/focal,-(xy.y-principal)/focal,-1);
        direction/=cv::norm(direction);
        double range=distance(mesh.vertices[id].p,cv::Vec3d(0,0,4));
        mesh.vertices[id].p=cv::Vec3d(0,0,4)+range*direction;
        ++moved;
    }
    return moved;
}
static void simplify_mesh(Mesh& mesh, double reduce) {
    std::vector<double> points;
    std::vector<int> faces;
    for (const auto& v : mesh.vertices)
        for (int c=0;c<3;++c) points.push_back(v.p[c]);
    for (auto f : mesh.faces)
        for (int i : {f.a,f.b,f.c}) faces.push_back(i);
    Simplify::vertices.clear(); Simplify::triangles.clear();
    for (size_t i=0;i<mesh.vertices.size();++i) {
        Simplify::Vertex v;
        v.p=vec3f(points[3*i],points[3*i+1],points[3*i+2]);
        Simplify::vertices.push_back(v);
    }
    for (auto f : mesh.faces) {
        Simplify::Triangle t{};
        t.v[0]=f.a;t.v[1]=f.b;t.v[2]=f.c;
        Simplify::triangles.push_back(t);
    }
    int target=int(std::round(mesh.faces.size()*(1-reduce/100.0)));
    Simplify::simplify_mesh(target,7,false,false);
    mesh.vertices.clear(); mesh.faces.clear();
    for (const auto& v : Simplify::vertices)
        mesh.vertices.push_back({cv::Vec3d(v.p.x,v.p.y,v.p.z)});
    for (const auto& f : Simplify::triangles)
        mesh.faces.push_back({f.v[0],f.v[1],f.v[2]});
}
static void color_vertices(Mesh& mesh, const cv::Mat& rgb) {
    const int n=rgb.rows;
    const double focal=n/(2*std::tan(CV_PI/6));
    const double principal=(n-1)*0.5;
    for (auto& v : mesh.vertices) {
        double z=std::max(4-v.p[2],1e-8);
        double x=std::clamp(focal*v.p[0]/z+principal,0.0,double(n-1));
        double y=std::clamp(-focal*v.p[1]/z+principal,0.0,double(n-1));
        int x0=int(x), y0=int(y), x1=std::min(x0+1,n-1), y1=std::min(y0+1,n-1);
        double wx=x-x0, wy=y-y0;
        auto a=rgb.at<cv::Vec3b>(y0,x0), b=rgb.at<cv::Vec3b>(y0,x1);
        auto c=rgb.at<cv::Vec3b>(y1,x0), d=rgb.at<cv::Vec3b>(y1,x1);
        for (int k=0;k<3;++k)
            v.color[k]=cv::saturate_cast<uchar>(std::nearbyint(
                (1-wy)*((1-wx)*a[k]+wx*b[k])+wy*((1-wx)*c[k]+wx*d[k])));
        v.color[3]=255;
    }
}
struct DisjointSet {
    std::vector<int> parent, size;
    explicit DisjointSet(size_t n):parent(n),size(n,1){std::iota(parent.begin(),parent.end(),0);}
    int find(int x){while(parent[x]!=x){parent[x]=parent[parent[x]];x=parent[x];}return x;}
    void join(int a,int b){a=find(a);b=find(b);if(a==b)return;
        if(size[a]<size[b])std::swap(a,b);parent[b]=a;size[a]+=size[b];}
};
static uint64_t edge_key(int a,int b) {
    if(a>b)std::swap(a,b);
    return (uint64_t(uint32_t(a))<<32)|uint32_t(b);
}
static void filter_mesh_by_area(Mesh& mesh,double tau=0.001) {
    const auto started=std::chrono::steady_clock::now();
    std::set<std::array<int,3>> seen;
    std::vector<Face> clean;
    clean.reserve(mesh.faces.size());
    for(auto f:mesh.faces) {
        if(f.a==f.b||f.b==f.c||f.c==f.a)continue;
        const auto& a=mesh.vertices[f.a].p;
        const auto& b=mesh.vertices[f.b].p;
        const auto& c=mesh.vertices[f.c].p;
        if(cv::norm((b-a).cross(c-a))<=1e-15)continue;
        std::array<int,3> key{f.a,f.b,f.c};std::sort(key.begin(),key.end());
        if(seen.insert(key).second)clean.push_back(f);
    }
    mesh.faces.swap(clean);compact_mesh(mesh);
    if(mesh.faces.empty())throw std::runtime_error("no triangles remain after mesh cleanup");
    DisjointSet groups(mesh.faces.size());
    std::unordered_map<uint64_t,int> owner;
    owner.reserve(mesh.faces.size()*2);
    for(size_t i=0;i<mesh.faces.size();++i) {
        auto f=mesh.faces[i];
        for(auto [a,b]:{std::pair{f.a,f.b},std::pair{f.b,f.c},std::pair{f.c,f.a}}) {
            auto [it,inserted]=owner.emplace(edge_key(a,b),int(i));
            if(!inserted)groups.join(int(i),it->second);
        }
    }
    std::unordered_map<int,double> areas;
    for(size_t i=0;i<mesh.faces.size();++i) {
        auto f=mesh.faces[i];
        const auto& a=mesh.vertices[f.a].p;
        const auto& b=mesh.vertices[f.b].p;
        const auto& c=mesh.vertices[f.c].p;
        areas[groups.find(int(i))]+=0.5*cv::norm((b-a).cross(c-a));
    }
    const size_t before_components=areas.size(),before_vertices=mesh.vertices.size(),
                 before_faces=mesh.faces.size();
    double largest=0;for(const auto& [id,area]:areas)largest=std::max(largest,area);
    std::vector<Face> kept;kept.reserve(mesh.faces.size());
    std::set<int> kept_components;
    for(size_t i=0;i<mesh.faces.size();++i) {
        int id=groups.find(int(i));
        if(areas[id]>=largest*tau){kept.push_back(mesh.faces[i]);kept_components.insert(id);}
    }
    mesh.faces.swap(kept);compact_mesh(mesh);
    auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::cout<<"Area filter (tau="<<tau<<"): components/vertices/faces "
             <<before_components<<"/"<<before_vertices<<"/"<<before_faces<<" -> "
             <<kept_components.size()<<"/"<<mesh.vertices.size()<<"/"<<mesh.faces.size()
             <<" | "<<seconds<<"s\n";
}
static size_t split_bowtie_vertices(Mesh& mesh) {
    const size_t original=mesh.vertices.size();
    std::vector<std::vector<int>> incident(original);
    for(size_t i=0;i<mesh.faces.size();++i)
        for(int v:{mesh.faces[i].a,mesh.faces[i].b,mesh.faces[i].c})incident[v].push_back(int(i));
    size_t splits=0;
    for(size_t vertex=0;vertex<original;++vertex) {
        const auto& ids=incident[vertex];
        if(ids.size()<2)continue;
        DisjointSet fans(ids.size());
        std::unordered_map<int,int> neighbor_owner;
        for(size_t local=0;local<ids.size();++local) {
            auto f=mesh.faces[ids[local]];
            for(int other:{f.a,f.b,f.c})if(other!=int(vertex)) {
                auto [it,added]=neighbor_owner.emplace(other,int(local));
                if(!added)fans.join(int(local),it->second);
            }
        }
        std::map<int,std::vector<int>> groups;
        for(size_t local=0;local<ids.size();++local)
            groups[fans.find(int(local))].push_back(ids[local]);
        bool first=true;
        for(const auto& [root,faces]:groups) {
            if(first){first=false;continue;}
            std::set<int> neighbors;
            for(int face_id:faces) {
                auto f=mesh.faces[face_id];
                for(int other:{f.a,f.b,f.c})if(other!=int(vertex))neighbors.insert(other);
            }
            cv::Vec3d center(0,0,0);
            for(int other:neighbors)center+=mesh.vertices[other].p;
            center/=double(neighbors.size());
            Vertex duplicate=mesh.vertices[vertex];
            duplicate.p+=0.05*(center-duplicate.p);
            int replacement=int(mesh.vertices.size());mesh.vertices.push_back(duplicate);
            for(int face_id:faces) {
                auto& f=mesh.faces[face_id];
                if(f.a==int(vertex))f.a=replacement;
                if(f.b==int(vertex))f.b=replacement;
                if(f.c==int(vertex))f.c=replacement;
            }
            ++splits;
        }
    }
    return splits;
}
static size_t untangle_camera_projection(Mesh& mesh) {
    const size_t n=mesh.vertices.size();
    std::vector<cv::Vec2d> q(n);
    std::vector<double> depth(n);
    for(size_t i=0;i<n;++i) {
        depth[i]=4-mesh.vertices[i].p[2];
        if(depth[i]<=0)throw std::runtime_error("camera rays closing needs all vertices in front of camera");
        q[i]=cv::Vec2d(mesh.vertices[i].p[0]/depth[i],mesh.vertices[i].p[1]/depth[i]);
    }
    std::vector<std::vector<int>> neighbors(n);
    for(auto f:mesh.faces)
        for(auto [a,b]:{std::pair{f.a,f.b},std::pair{f.b,f.c},std::pair{f.c,f.a}}){
            neighbors[a].push_back(b);neighbors[b].push_back(a);
        }
    double sign=0;size_t remaining=0;
    for(int round=0;round<=100;++round) {
        std::vector<double> areas;areas.reserve(mesh.faces.size());
        for(auto f:mesh.faces) {
            auto a=q[f.b]-q[f.a],b=q[f.c]-q[f.a];
            areas.push_back(a[0]*b[1]-a[1]*b[0]);
        }
        if(round==0) {
            double middle=median(areas);
            sign=(middle>0?1:(middle<0?-1:0));
            if(!sign)throw std::runtime_error("cannot determine projected mesh orientation");
        }
        std::vector<bool> bad(n,false);
        remaining=0;
        for(size_t i=0;i<areas.size();++i)if(areas[i]*sign<=0) {
            auto f=mesh.faces[i];bad[f.a]=bad[f.b]=bad[f.c]=true;
        }
        for(bool flag:bad)if(flag)++remaining;
        if(!remaining)break;
        std::vector<cv::Vec2d> next=q;
        for(size_t i=0;i<n;++i)if(bad[i]) {
            cv::Vec2d sum(0,0);
            for(int other:neighbors[i])sum+=q[other];
            if(!neighbors[i].empty())next[i]=sum/double(neighbors[i].size());
        }
        q.swap(next);
    }
    for(size_t i=0;i<n;++i) {
        mesh.vertices[i].p[0]=q[i][0]*depth[i];
        mesh.vertices[i].p[1]=q[i][1]*depth[i];
    }
    return remaining;
}
static void camera_rays_close_mesh(Mesh& mesh,double back_plane_offset) {
    const auto started=std::chrono::steady_clock::now();
    if(!std::isfinite(back_plane_offset)||back_plane_offset<=0)
        throw std::runtime_error("camera_ray_depth must be positive and finite");
    size_t splits=split_bowtie_vertices(mesh);
    size_t folds=untangle_camera_projection(mesh);
    if(folds)std::cout<<"Camera rays closing: warning, "<<folds<<" folded vertices remain\n";
    cv::Vec3d lower=mesh.vertices.front().p,upper=lower;
    for(const auto& v:mesh.vertices)
        for(int axis=0;axis<3;++axis){lower[axis]=std::min(lower[axis],v.p[axis]);
            upper[axis]=std::max(upper[axis],v.p[axis]);}
    double span=std::max({upper[0]-lower[0],upper[1]-lower[1],upper[2]-lower[2]});
    double back_z=lower[2]-back_plane_offset*span;
    const int n=int(mesh.vertices.size());
    std::vector<std::pair<int,int>> oriented;
    oriented.reserve(mesh.faces.size()*3);
    std::unordered_map<uint64_t,int> counts;
    counts.reserve(mesh.faces.size()*2);
    for(auto f:mesh.faces)
        for(auto [a,b]:{std::pair{f.a,f.b},std::pair{f.b,f.c},std::pair{f.c,f.a}}){
            oriented.emplace_back(a,b);++counts[edge_key(a,b)];
        }
    for(const auto& [key,count]:counts)if(count>2)
        throw std::runtime_error("mesh has non-manifold edges; cannot close along camera rays");
    Mesh closed;closed.vertices=mesh.vertices;
    closed.vertices.reserve(size_t(n)*2);
    for(int i=0;i<n;++i) {
        Vertex back=mesh.vertices[i];
        double scale=(back_z-4)/(back.p[2]-4);
        back.p=cv::Vec3d(0,0,4)+scale*(back.p-cv::Vec3d(0,0,4));
        closed.vertices.push_back(back);
    }
    closed.faces.reserve(mesh.faces.size()*2+oriented.size()/2);
    for(auto f:mesh.faces)closed.faces.push_back(f);
    for(auto f:mesh.faces)closed.faces.push_back({f.c+n,f.b+n,f.a+n});
    for(auto [a,b]:oriented)if(counts[edge_key(a,b)]==1) {
        closed.faces.push_back({b,a,a+n});
        closed.faces.push_back({b,a+n,b+n});
    }
    double volume6=0;
    for(auto f:closed.faces){auto a=closed.vertices[f.a].p,b=closed.vertices[f.b].p,c=closed.vertices[f.c].p;
        volume6+=a.dot(b.cross(c));}
    if(volume6<0)for(auto& f:closed.faces)std::swap(f.b,f.c);
    std::vector<uint64_t> keys;keys.reserve(closed.faces.size()*3);
    for(auto f:closed.faces)
        for(auto [a,b]:{std::pair{f.a,f.b},std::pair{f.b,f.c},std::pair{f.c,f.a}})
            keys.push_back(edge_key(a,b));
    std::sort(keys.begin(),keys.end());
    size_t boundary=0,nonmanifold=0;
    for(size_t i=0;i<keys.size();) {
        size_t j=i+1;while(j<keys.size()&&keys[j]==keys[i])++j;
        if(j-i==1)++boundary;else if(j-i>2)++nonmanifold;
        i=j;
    }
    auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::cout<<"Camera rays closing: back plane z="<<back_z
             <<" | split fan vertices="<<splits<<" | vertices="<<closed.vertices.size()
             <<" faces="<<closed.faces.size()<<" | boundary edges="<<boundary
             <<" non-manifold edges="<<nonmanifold<<" watertight="
             <<(boundary==0&&nonmanifold==0?"True":"False")<<" | "<<seconds<<"s\n";
    if(boundary||nonmanifold)throw std::runtime_error("camera rays closing produced an open or non-manifold mesh");
    mesh=std::move(closed);
}
static void save_obj(const Mesh& mesh, const fs::path& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << std::fixed << std::setprecision(8);
    for (const auto& v : mesh.vertices)
        out << "v " << v.p[0] << ' ' << v.p[1] << ' ' << v.p[2] << ' '
            << v.color[0]/255.0 << ' ' << v.color[1]/255.0 << ' ' << v.color[2]/255.0 << '\n';
    for (auto f : mesh.faces) out << "f " << f.a+1 << ' ' << f.b+1 << ' ' << f.c+1 << '\n';
}
static void save_stl(const Mesh& mesh, const fs::path& path) {
    std::ofstream out(path,std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    std::array<char,80> header{}; out.write(header.data(),header.size());
    uint32_t count=uint32_t(mesh.faces.size());
    out.write(reinterpret_cast<const char*>(&count),4);
    auto write_float=[&](float v){out.write(reinterpret_cast<const char*>(&v),4);};
    for (auto f : mesh.faces) {
        auto a=mesh.vertices[f.a].p,b=mesh.vertices[f.b].p,c=mesh.vertices[f.c].p;
        auto normal=(b-a).cross(c-a);
        double length=cv::norm(normal);
        if (length>0) normal/=length;
        for (int k=0;k<3;++k) write_float(float(normal[k]));
        for (auto v : {a,b,c})
            for (int k=0;k<3;++k) write_float(float(v[k]));
        uint16_t attribute=0;
        out.write(reinterpret_cast<const char*>(&attribute),2);
    }
}
static void append_bytes(std::vector<uint8_t>& dst,const void* src,size_t n) {
    auto p=reinterpret_cast<const uint8_t*>(src);
    dst.insert(dst.end(),p,p+n);
}
static void pad4(std::vector<uint8_t>& data, uint8_t value=0) {
    while (data.size()%4) data.push_back(value);
}
static void save_glb(const Mesh& mesh, const fs::path& path) {
    std::vector<uint8_t> bin;
    const size_t position_offset=bin.size();
    cv::Vec3d lower(1e30,1e30,1e30), upper(-1e30,-1e30,-1e30);
    for (const auto& v : mesh.vertices)
        for (int k=0;k<3;++k) {
            float x=float(v.p[k]); append_bytes(bin,&x,4);
            lower[k]=std::min(lower[k],v.p[k]);
            upper[k]=std::max(upper[k],v.p[k]);
        }
    const size_t color_offset=bin.size();
    for (const auto& v : mesh.vertices) append_bytes(bin,v.color.val,4);
    const size_t index_offset=bin.size();
    for (auto f : mesh.faces)
        for (int i : {f.a,f.b,f.c}) {
            uint32_t value=uint32_t(i);
            append_bytes(bin,&value,4);
        }
    pad4(bin);
    json min=json::array(),max=json::array();
    for (int k=0;k<3;++k){min.push_back(lower[k]);max.push_back(upper[k]);}
    json gltf={
      {"asset",{{"version","2.0"}}},
      {"scene",0},{"scenes",json::array({{{"nodes",json::array({0})}}})},
      {"nodes",json::array({{{"mesh",0}}})},
      {"meshes",json::array({{{"primitives",json::array({{{"attributes",{{"POSITION",0},{"COLOR_0",1}}},{"indices",2},{"mode",4}}})}}})},
      {"buffers",json::array({{{"byteLength",bin.size()}}})},
      {"bufferViews",json::array({
         {{"buffer",0},{"byteOffset",position_offset},{"byteLength",mesh.vertices.size()*12},{"target",34962}},
         {{"buffer",0},{"byteOffset",color_offset},{"byteLength",mesh.vertices.size()*4},{"target",34962}},
         {{"buffer",0},{"byteOffset",index_offset},{"byteLength",mesh.faces.size()*12},{"target",34963}}})},
      {"accessors",json::array({
         {{"bufferView",0},{"componentType",5126},{"count",mesh.vertices.size()},{"type","VEC3"},{"min",min},{"max",max}},
         {{"bufferView",1},{"componentType",5121},{"count",mesh.vertices.size()},{"type","VEC4"},{"normalized",true}},
         {{"bufferView",2},{"componentType",5125},{"count",mesh.faces.size()*3},{"type","SCALAR"}}})}
    };
    std::string text=gltf.dump();
    while(text.size()%4)text.push_back(' ');
    std::ofstream out(path,std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    auto write32=[&](uint32_t v){out.write(reinterpret_cast<const char*>(&v),4);};
    out.write("glTF",4);write32(2);write32(uint32_t(12+8+text.size()+8+bin.size()));
    write32(uint32_t(text.size()));out.write("JSON",4);out.write(text.data(),text.size());
    write32(uint32_t(bin.size()));out.write("BIN\0",4);
    out.write(reinterpret_cast<const char*>(bin.data()),bin.size());
}
static void save_mesh(const Mesh& mesh, const fs::path& path,const std::string& type) {
    if (type=="obj") save_obj(mesh,path);
    else if (type=="stl") save_stl(mesh,path);
    else if (type=="glb") save_glb(mesh,path);
}
static void render_preview(const Mesh& mesh, int n, const fs::path& path) {
    cv::Mat pixels(n,n,CV_8UC3,cv::Scalar(255,255,255));
    std::vector<float> zbuffer(size_t(n)*n,std::numeric_limits<float>::infinity());
    const double focal=n/(2*std::tan(CV_PI/6)), principal=(n-1)*0.5;
    cv::Vec3d light(0.35,0.5,0.8);light/=cv::norm(light);
    for (auto f : mesh.faces) {
        const auto& a=mesh.vertices[f.a],&b=mesh.vertices[f.b],&c=mesh.vertices[f.c];
        std::array<const Vertex*,3> v{&a,&b,&c};
        double z[3];cv::Point2d xy[3];
        bool visible=true;
        for (int i=0;i<3;++i) {
            z[i]=4-v[i]->p[2];
            if (z[i]<=1e-5) visible=false;
            xy[i].x=focal*v[i]->p[0]/std::max(z[i],1e-5)+principal+0.5;
            xy[i].y=-focal*v[i]->p[1]/std::max(z[i],1e-5)+principal+0.5;
        }
        if (!visible)continue;
        double area=(xy[1].x-xy[0].x)*(xy[2].y-xy[0].y)
                    -(xy[1].y-xy[0].y)*(xy[2].x-xy[0].x);
        if(std::abs(area)<1e-8)continue;
        auto normal=(b.p-a.p).cross(c.p-a.p);
        double len=cv::norm(normal); if(len>0)normal/=len;
        double brightness=0.55+0.45*std::abs(normal.dot(light));
        cv::Vec3b color;
        for(int k=0;k<3;++k)
            color[k]=uchar(std::clamp((int(a.color[k])+int(b.color[k])+int(c.color[k]))/3,0,255));
        int left=std::max(0,int(std::floor(std::min({xy[0].x,xy[1].x,xy[2].x}))));
        int right=std::min(n-1,int(std::ceil(std::max({xy[0].x,xy[1].x,xy[2].x}))));
        int top=std::max(0,int(std::floor(std::min({xy[0].y,xy[1].y,xy[2].y}))));
        int bottom=std::min(n-1,int(std::ceil(std::max({xy[0].y,xy[1].y,xy[2].y}))));
        for(int y=top;y<=bottom;++y)for(int x=left;x<=right;++x) {
            double px=x+0.5,py=y+0.5;
            double w0=((xy[1].x-px)*(xy[2].y-py)-(xy[1].y-py)*(xy[2].x-px))/area;
            double w1=((xy[2].x-px)*(xy[0].y-py)-(xy[2].y-py)*(xy[0].x-px))/area;
            double w2=1-w0-w1;
            if(w0<-1e-6||w1<-1e-6||w2<-1e-6)continue;
            float depth=float(1/(w0/z[0]+w1/z[1]+w2/z[2]));
            if(depth<zbuffer[size_t(y)*n+x]) {
                zbuffer[size_t(y)*n+x]=depth;
                for(int k=0;k<3;++k)pixels.at<cv::Vec3b>(y,x)[k]=uchar(brightness*color[k]);
            }
        }
    }
    cv::Mat bgr;cv::cvtColor(pixels,bgr,cv::COLOR_RGB2BGR);
    if(!cv::imwrite(path.string(),bgr,{cv::IMWRITE_JPEG_QUALITY,95}))
        throw std::runtime_error("cannot write preview " + path.string());
}
static std::string short_hash(const std::string& bytes) {
    uint64_t hash=14695981039346656037ull;
    for(unsigned char byte:bytes) {
        hash^=byte;
        hash*=1099511628211ull;
    }
    std::ostringstream result;
    result<<std::hex<<std::setfill('0')<<std::setw(10)<<(hash&0xffffffffffull);
    return result.str();
}
static int latest_epoch(const fs::path& folder) {
    int latest=-1;
    const std::string prefix="correction_pretrained_small_epoch";
    for(const auto& file:fs::directory_iterator(folder)) {
        std::string stem=file.path().stem().string();
        if(file.path().extension()!=".onnx" || stem.rfind(prefix,0)!=0)continue;
        std::string number=stem.substr(prefix.size());
        if(!number.empty() &&
           std::all_of(number.begin(),number.end(),[](char c){return c>='0'&&c<='9';}))
            latest=std::max(latest,std::stoi(number));
    }
    if(latest<0)throw std::runtime_error("no correction ONNX checkpoint found");
    return latest;
}
static std::string config_tag(const Entry& entry,const Options& opts,int epoch) {
    std::string absolute=fs::absolute(entry.path).lexically_normal().string();
    std::transform(absolute.begin(),absolute.end(),absolute.begin(),
                   [](unsigned char c){return char(std::tolower(c));});
    json config={
       {"file",absolute},{"mesh_types",entry.mesh_types},{"reduce",entry.reduce},
       {"bilateral",entry.bilateral},{"watertight",entry.watertight},
       {"checkpoint","pretrained_small_epoch"+std::to_string(epoch)},
       {"resolution",opts.resolution},{"usingbrnet",opts.usingbrnet},
       {"onnx",opts.onnx||opts.onnxcpu||opts.onnxcuda},
       {"onnxcpu",opts.onnxcpu},{"showmask",opts.showmask}
    };
    if(entry.watertight)config["camera_ray_depth"]=opts.camera_ray_depth;
    std::sort(config["mesh_types"].begin(),config["mesh_types"].end());
    return ".cfg"+short_hash(config.dump());
}
static std::string variant_name(const Options& opts,const Entry& entry,
                                const Prediction& prediction,int epoch) {
    std::string variant;
    if(prediction.size!=256)variant+="."+std::to_string(prediction.size);
    if(opts.onnx||opts.onnxcpu||opts.onnxcuda) {
        variant+=".onnx";
        if(opts.onnxcpu)variant+=".cpu";
    }
    if(prediction.cuda)variant+=".cuda";
    variant+=config_tag(entry,opts,epoch);
    if(opts.usingbrnet)variant+=".brnet";
    if(entry.bilateral)variant+=".bilateral";
    if(entry.reduce>0) {
        std::ostringstream s;s<<entry.reduce;
        std::string number=s.str();
        std::replace(number.begin(),number.end(),'.','p');
        variant+=".reduce"+number;
    }
    variant+=".area0p001";
    if(entry.watertight) {
        std::ostringstream s;s<<opts.camera_ray_depth;
        auto number=s.str();std::replace(number.begin(),number.end(),'.','p');
        variant+=".rays"+number;
    } else variant+=".nonwatertight";
    return variant;
}
static void process_entry(OnnxModels& models,const Options& opts,
                          const Entry& entry,int epoch) {
    std::cout << "Reading image..." << std::endl;
    cv::Mat bgr=cv::imread(entry.path.string(),cv::IMREAD_COLOR);
    if(bgr.empty())throw std::runtime_error("cannot read input image");
    cv::Mat original;cv::cvtColor(bgr,original,cv::COLOR_BGR2RGB);
    int size=choose_resolution(original,opts.resolution);
    std::cout<<"Input image: "<<original.cols<<"x"<<original.rows
             <<" | inference resolution: "<<size<<"x"<<size<<"\n";
    Prediction prediction=predict_onnx(models,original,size,epoch,opts.usingbrnet);
    if(opts.usingbrnet) {
        size_t foreground=std::count_if(prediction.foreground.begin(),
            prediction.foreground.end(),[](float x){return x>=0.5f;});
        std::cout<<"BiRefNet foreground pixels: "<<foreground
                 <<"/"<<prediction.foreground.size()<<"\n";
    }
    std::cout << "Building mesh..." << std::endl;
    Mesh mesh=back_project(prediction,opts.usingbrnet);
    if(mesh.faces.empty())throw std::runtime_error("valid pixels did not form any mesh faces");
    auto [removed,limit]=remove_discontinuity(mesh);
    std::cout<<"Depth discontinuity filter: removed "<<removed
             <<" triangles (edge limit="<<limit<<")\n";
    if(mesh.faces.empty())throw std::runtime_error("all triangles crossed a depth discontinuity");
    if(entry.bilateral) {
        std::cout<<"Applying bilateral mesh smoothing...\n";
        bilateral_smooth(mesh);
        if(opts.usingbrnet) {
            size_t moved=fit_boundary_to_brnet_contour(mesh,prediction);
            std::cout<<"Marching squares 0.5 contour: adjusted "<<moved
                     <<" boundary vertices\n";
        }
    }
    compact_mesh(mesh);
    if(entry.reduce>0) {
        std::cout << "Simplifying mesh..." << std::endl;
        size_t before=mesh.faces.size();
        simplify_mesh(mesh,entry.reduce);
        std::cout<<"Reduced mesh: "<<before<<" -> "<<mesh.faces.size()
                 <<" faces (requested "<<entry.reduce<<"%)\n";
    }
    auto [after,unused]=remove_discontinuity(mesh,limit);
    if(after)compact_mesh(mesh);
    if(mesh.faces.empty())throw std::runtime_error("no triangles remain after filtering");
    cv::Mat rgb=pillow_resize(original,size,size,true);
    color_vertices(mesh,rgb);
    filter_mesh_by_area(mesh);
    if(entry.watertight)camera_rays_close_mesh(mesh,opts.camera_ray_depth);
    std::cout << "Exporting outputs..." << std::endl;
    fs::path output=opts.output.empty()?entry.path.parent_path():fs::u8path(opts.output);
    if(output.empty())output=".";
    fs::create_directories(output);
    std::string base=entry.path.stem().string()+".pretrained_small_epoch"
       +std::to_string(epoch)+variant_name(opts,entry,prediction,epoch)+".inferred";
    if(opts.showmask&&opts.usingbrnet) {
        cv::Mat mask(size,size,CV_8U);
        for(size_t i=0;i<prediction.foreground.size();++i)
            mask.data[i]=prediction.foreground[i]>=0.5f?255:0;
        fs::path path=output/(base+".mask.png");
        cv::imwrite(path.string(),mask);
        std::cout<<"mask="<<path.string()<<"\n";
    }
    for(const auto& type:entry.mesh_types) {
        fs::path path=output/(base+"."+type);
        save_mesh(mesh,path,type);
        std::cout<<"mesh="<<path.string()<<" | vertices="<<mesh.vertices.size()
                 <<" faces="<<mesh.faces.size()<<"\n";
    }
    fs::path preview=output/(base+".jpg");
    std::cout << "Rendering preview..." << std::endl;
    render_preview(mesh,size,preview);
    std::cout<<"render="<<preview.string()<<"\n";
}

int main(int argc, char** argv) {
    try {
        std::cout << std::unitbuf;
        print_banner();
        auto options = parse_args(argc, argv);
        std::cout << "Scanning input images..." << std::endl;
        auto scan = collect(options);
        print_input_summary(scan);
        if (scan.unique.empty()) {
            std::cout << "No valid images to process.\n";
            return 0;
        }
        const fs::path folder=fs::path(argv[0]).parent_path()/"checkpoints_depth_fullres";
        int epoch=options.epoch==-1?latest_epoch(folder):options.epoch;
        std::cout << "Selected ONNX correction: "
                  << (folder/("correction_pretrained_small_epoch"+std::to_string(epoch)+".onnx")).string()
                  << std::endl;
        OnnxModels models(folder,options.onnxcpu,options.onnxcuda);
        int succeeded=0,skipped=0,failed=0;
        for(size_t i=0;i<scan.unique.size();++i) {
            try {
                std::cout<<"\n========================================================================\n"
                         <<"\033[31mImage "<<i+1<<"/"<<scan.unique.size()<<"\033[0m: "
                         <<scan.unique[i].path.string()<<" | type=";
                for(size_t j=0;j<scan.unique[i].mesh_types.size();++j)
                    std::cout<<(j?";":"")<<scan.unique[i].mesh_types[j];
                std::cout<<" | reduce="<<scan.unique[i].reduce
                         <<"% | bilateral="<<(scan.unique[i].bilateral?"True":"False")
                         <<" | watertight="<<(scan.unique[i].watertight?"True":"False")<<"\n"
                         <<"========================================================================\n";
                process_entry(models,options,scan.unique[i],epoch);
                ++succeeded;
            } catch(const std::exception& e) {
                ++failed;
                std::cerr<<"Failed image "<<i+1<<"/"<<scan.unique.size()<<": "
                         <<scan.unique[i].path.string()<<" | "<<e.what()<<"\n";
            }
        }
        std::cout<<"Completed "<<scan.unique.size()<<" images | succeeded="<<succeeded
                 <<" | skipped="<<skipped<<" | failed="<<failed<<".\n";
        return failed?1:0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
