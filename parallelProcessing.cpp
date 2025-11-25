#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <string>
#include <cmath>
#include <filesystem>
#include <omp.h>
#include <fstream>
using namespace cv;
using namespace std;
namespace fs = std::filesystem;
using steady_clock = std::chrono::steady_clock;

Mat normalize_image_channels(const Mat& img) {
    Mat out;
    if (img.channels() == 4) {
        cvtColor(img, out, COLOR_BGRA2BGR);     // remove alpha
    }
    else if (img.channels() == 1) {
        cvtColor(img, out, COLOR_GRAY2BGR);     // convert grayscale to 3-channel
    }
    else {
        out = img.clone();                      // already CV_8UC3
    }
    return out;
}
void print_usage(const char* prog) {
    cout << "Usage:\n";
    cout << prog << " <mode> <input_path> <output_path> [options]\n";
    cout << "Modes:\n";
    cout << "  gaussian - apply parallel Gaussian blur. Options: <ksize> <sigma>\n";
    cout << "  histeq   - apply parallel histogram equalization.\n";
    cout << "If <input_path> is a folder, all images inside it will be processed.\n";
}

double compute_psnr(const Mat& I1, const Mat& I2) {
    CV_Assert(I1.type() == I2.type() && I1.size() == I2.size());
    Mat s1;
    absdiff(I1, I2, s1);
    s1.convertTo(s1, CV_32F);
    s1 = s1.mul(s1);
    Scalar s = sum(s1);
    double sse = s.val[0] + s.val[1] + s.val[2];
    if (sse <= 1e-10) return 0;
    double mse = sse / (I1.channels() * I1.total());
    return 10.0 * log10((255 * 255) / mse);
}

vector<double> gaussian_kernel_1d(int ksize, double sigma) {
    vector<double> k(ksize);
    int half = ksize / 2;
    double sum = 0.0, s2 = 2.0 * sigma * sigma;
    for (int i = -half; i <= half; ++i) {
        double v = exp(-(i * i) / s2);
        k[i + half] = v;
        sum += v;
    }
    for (double &x : k) x /= sum;
    return k;
}

Mat convolve_horizontal_parallel(const Mat &src, const vector<double> &k) {
    int rows = src.rows, cols = src.cols, channels = src.channels();
    int half = k.size() / 2;
    Mat dst = Mat::zeros(src.size(), src.type());

    #pragma omp parallel for collapse(2)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int ch = 0; ch < channels; ++ch) {
                double acc = 0.0;
                for (int i = -half; i <= half; ++i) {
                    int cc = std::clamp(c + i, 0, cols - 1);
                    if (channels == 1)
                        acc += k[i + half] * src.at<uchar>(r, cc);
                    else
                        acc += k[i + half] * src.at<Vec3b>(r, cc)[ch];
                }
                if (channels == 1)
                    dst.at<uchar>(r, c) = static_cast<uchar>(std::round(acc));
                else
                    dst.at<Vec3b>(r, c)[ch] = static_cast<uchar>(std::round(acc));
            }
        }
    }
    return dst;
}

Mat convolve_vertical_parallel(const Mat &src, const vector<double> &k) {
    int rows = src.rows, cols = src.cols, channels = src.channels();
    int half = k.size() / 2;
    Mat dst = Mat::zeros(src.size(), src.type());

    #pragma omp parallel for collapse(2)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int ch = 0; ch < channels; ++ch) {
                double acc = 0.0;
                for (int i = -half; i <= half; ++i) {
                    int rr = std::clamp(r + i, 0, rows - 1);
                    if (channels == 1)
                        acc += k[i + half] * src.at<uchar>(rr, c);
                    else
                        acc += k[i + half] * src.at<Vec3b>(rr, c)[ch];
                }
                if (channels == 1)
                    dst.at<uchar>(r, c) = static_cast<uchar>(std::round(acc));
                else
                    dst.at<Vec3b>(r, c)[ch] = static_cast<uchar>(std::round(acc));
            }
        }
    }
    return dst;
}

Mat parallel_gaussian_blur(const Mat &src, int ksize, double sigma) {
    // cout<<"Size:"<<src.size()<<"\n";
    vector<double> k = gaussian_kernel_1d(ksize, sigma);
    Mat tmp = convolve_horizontal_parallel(src, k);
    Mat dst = convolve_vertical_parallel(tmp, k);
    return dst;
}

Mat parallel_hist_equalize_gray(const Mat &gray) {
    CV_Assert(gray.type() == CV_8UC1);
    vector<int> hist(256, 0);
    // cout<<"Size :"<<gray.size()<<"\n";
    #pragma omp parallel
    {
        vector<int> local_hist(256, 0);
        #pragma omp for nowait
        for (int r = 0; r < gray.rows; ++r)
            for (int c = 0; c < gray.cols; ++c)
                ++local_hist[gray.at<uchar>(r, c)];
        #pragma omp critical
        for (int i = 0; i < 256; ++i)
            hist[i] += local_hist[i];
    }

    int total = gray.rows * gray.cols;
    vector<int> cdf(256, 0);
    cdf[0] = hist[0];
    for (int i = 1; i < 256; ++i)
        cdf[i] = cdf[i - 1] + hist[i];

    vector<uchar> mapv(256);
    for (int i = 0; i < 256; ++i)
        mapv[i] = static_cast<uchar>(
            std::round(((double)(cdf[i] - cdf[0]) / (total - cdf[0])) * 255.0)
        );

    Mat dst = gray.clone();
    #pragma omp parallel for
    for (int r = 0; r < gray.rows; ++r)
        for (int c = 0; c < gray.cols; ++c)
            dst.at<uchar>(r, c) = mapv[gray.at<uchar>(r, c)];
    return dst;
}

Mat parallel_hist_equalize_color(const Mat &img) {
    // CV_Assert(img.type() == CV_8UC3);
        CV_Assert(img.depth() == CV_8U);

    Mat bgr;

    // Convert ANY input format → BGR (internally)
    if (img.channels() == 4)
        cvtColor(img, bgr, COLOR_BGRA2BGR);
    else if (img.channels() == 1)
        cvtColor(img, bgr, COLOR_GRAY2BGR);
    else
        bgr = img;
    Mat ycrcb;
    cvtColor(img, ycrcb, COLOR_BGR2YCrCb);
    vector<Mat> channels;
    split(ycrcb, channels);
    channels[0] = parallel_hist_equalize_gray(channels[0]);
    merge(channels, ycrcb);
    Mat dst;
    cvtColor(ycrcb, dst, COLOR_YCrCb2BGR);
    return dst;
}

void process_single_image(const string& mode, const string& inpath, const string& outpath,
                          int ksize, double sigma,
                          vector<int> thread_list, ofstream &fout) { // ===== CHANGED =====
    
    // Mat img = imread(inpath, IMREAD_UNCHANGED);
    Mat img = normalize_image_channels(imread(inpath, IMREAD_UNCHANGED));
    Mat final_output;
    if (img.empty()) {
        cerr << "Error: could not open " << inpath << "\n";
        return;
    }

    for (int t : thread_list) {
        omp_set_num_threads(t);

        auto t0 = steady_clock::now();
        Mat dst;

        if (mode == "gaussian")
            dst = parallel_gaussian_blur(img, ksize, sigma);
        else if (mode == "histeq")
            dst = (img.channels() == 1)
                    ? parallel_hist_equalize_gray(img)
                    : parallel_hist_equalize_color(img);

        auto t1 = steady_clock::now();
        double time_ms = chrono::duration<double, milli>(t1 - t0).count();

        fout << t << "," << time_ms << "\n";
        cout << "Threads = " << t << " | Time = " << time_ms << " ms\n";

        final_output = dst;   // keep latest output
    }

    imwrite(outpath, final_output);  
}
double process_image_with_threads(
        const string& mode, const Mat& img, int t,
        int ksize, double sigma)
{
    omp_set_num_threads(t);

    auto t0 = steady_clock::now();
    Mat dst;

    if (mode == "gaussian")
        dst = parallel_gaussian_blur(img, ksize, sigma);
    else if (mode == "histeq")
        dst = (img.channels() == 1)
                ? parallel_hist_equalize_gray(img)
                : parallel_hist_equalize_color(img);

    // Safety check — avoid crash if something went wrong
    if (dst.empty()) {
        cerr << "Error: dst is empty after processing!\n";
        return -1;
    }

    // Prevent optimization (safe for ANY number of channels)
    volatile uchar prevent = dst.data[0];

    auto t1 = steady_clock::now();
    return chrono::duration<double, milli>(t1 - t0).count();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        cout << "Usage: <mode> <input_path> <output_path> [ksize] [sigma]\n";
        return 1;
    }

    vector<int> thread_list = { 4,  8,  16};

    string mode = argv[1];
    string input_path = argv[2];
    string output_path = argv[3];
    int ksize = (argc >= 5) ? stoi(argv[4]) : 5;
    double sigma = (argc >= 6) ? stod(argv[5]) : 1.0;

    ofstream fout("scaling_resolution.csv");
    fout << "Threads,Time(ms)\n";

    // -------------- SINGLE IMAGE MODE -----------------
    if (!fs::is_directory(input_path)) {
        // Mat img = imread(input_path, IMREAD_UNCHANGED);
        Mat img = imread(input_path, IMREAD_COLOR);

        if (img.empty()) {
            cerr << "Error loading image\n";
            return 1;
        }
        process_single_image(mode, input_path, output_path,
                         ksize, sigma, thread_list, fout);
        return 0;
        // for (int t : thread_list) {
        //     double time_ms = process_image_with_threads(
        //                         mode, img, t, ksize, sigma);

        //     fout << t << "," << time_ms << "\n";
        //     cout << "Threads = " << t << " | Time = " << time_ms << " ms\n";
        // }

        // return 0;
    }

    // -------------- FOLDER MODE (AVERAGING) -----------------
    cout << "Batch folder mode: " << input_path << "\n";

    vector<string> image_files;

    for (auto& entry : fs::directory_iterator(input_path))
        if (entry.is_regular_file())
            image_files.push_back(entry.path().string());

    if (image_files.empty()) {
        // cout << "No images in folder\n";
        // return 1;
        cerr << "ERROR: No valid images found in folder: " << input_path << "\n";
        return 1;
    }

    for (int t : thread_list) {
        double total = 0;
        int count = 0;

        for (auto& file : image_files) {
            // Mat img = imread(file, IMREAD_UNCHANGED);
            Mat img = imread(file, IMREAD_COLOR);
            if (img.empty()) continue;

            total += process_image_with_threads(
                        mode, img, t, ksize, sigma);

            count++;
        }

        double avg = total / count;
        fout << t << "," << avg << "\n";

        cout << "Threads = " << t << " | Avg Time = "
             << avg << " ms over " << count << " images\n";
    }

    return 0;
}

