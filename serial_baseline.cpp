#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <string>
#include <cmath>
#include <filesystem> // for directory traversal

using namespace cv;
using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;

// Utility: print usage
void print_usage(const char* prog) {
    cout << "Usage:\n";
    cout << prog << " <mode> <input_path> <output_path> [options]\n";
    cout << "Modes:\n";
    cout << "  gaussian - apply Gaussian blur. Options: <ksize> <sigma>\n";
    cout << "  histeq   - apply histogram equalization\n";
    cout << "If input_path is a folder, all images inside are processed.\n";
    cout << "Examples:\n";
    cout << "  " << prog << " gaussian input.jpg out.jpg 7 1.5\n";
    cout << "  " << prog << " histeq ./input_images ./output_folder\n";
}

// Create 1D Gaussian kernel (normalized)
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

// Convolution with 1D kernel horizontally
Mat convolve_horizontal(const Mat &src, const vector<double> &k) {
    int rows = src.rows, cols = src.cols, channels = src.channels();
    int half = k.size() / 2;
    Mat dst = Mat::zeros(src.size(), src.type());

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
                    dst.at<uchar>(r, c) = static_cast<uchar>(round(acc));
                else
                    dst.at<Vec3b>(r, c)[ch] = static_cast<uchar>(round(acc));
            }
        }
    }
    return dst;
}

// Convolution with 1D kernel vertically
Mat convolve_vertical(const Mat &src, const vector<double> &k) {
    int rows = src.rows, cols = src.cols, channels = src.channels();
    int half = k.size() / 2;
    Mat dst = Mat::zeros(src.size(), src.type());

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
                    dst.at<uchar>(r, c) = static_cast<uchar>(round(acc));
                else
                    dst.at<Vec3b>(r, c)[ch] = static_cast<uchar>(round(acc));
            }
        }
    }
    return dst;
}

// Serial Gaussian Blur using separable kernel
Mat serial_gaussian_blur(const Mat &src, int ksize, double sigma) {
    CV_Assert(ksize % 2 == 1 && ksize >= 1);
    vector<double> k = gaussian_kernel_1d(ksize, sigma);
    Mat tmp = convolve_horizontal(src, k);
    Mat dst = convolve_vertical(tmp, k);
    return dst;
}

// Serial histogram equalization (grayscale)
Mat serial_hist_equalize_gray(const Mat &gray) {
    CV_Assert(gray.type() == CV_8UC1);
    vector<int> hist(256, 0);
    for (int r = 0; r < gray.rows; ++r)
        for (int c = 0; c < gray.cols; ++c)
            ++hist[gray.at<uchar>(r, c)];

    int total = gray.rows * gray.cols;
    vector<int> cdf(256);
    cdf[0] = hist[0];
    for (int i = 1; i < 256; ++i) cdf[i] = cdf[i - 1] + hist[i];

    vector<uchar> mapv(256);
    for (int i = 0; i < 256; ++i)
        mapv[i] = static_cast<uchar>(round(((double)(cdf[i] - cdf[0]) / (total - cdf[0])) * 255.0));

    Mat dst = gray.clone();
    for (int r = 0; r < gray.rows; ++r)
        for (int c = 0; c < gray.cols; ++c)
            dst.at<uchar>(r, c) = mapv[gray.at<uchar>(r, c)];

    return dst;
}

// Serial histogram equalization (color, YCrCb)
Mat serial_hist_equalize_color(const Mat &img) {
    CV_Assert(img.type() == CV_8UC3);
    Mat ycrcb;
    cvtColor(img, ycrcb, COLOR_BGR2YCrCb);
    vector<Mat> channels;
    split(ycrcb, channels);
    channels[0] = serial_hist_equalize_gray(channels[0]);
    merge(channels, ycrcb);
    Mat dst;
    cvtColor(ycrcb, dst, COLOR_YCrCb2BGR);
    return dst;
}

// Compute PSNR between two images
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

int main(int argc, char** argv) {
    if (argc < 4) {
        print_usage(argv[0]);
        return 1;
    }

    string mode = argv[1];
    string inpath = argv[2];
    string outpath = argv[3];

    // If input is a directory -> batch processing
    if (fs::is_directory(inpath)) {
        fs::create_directories(outpath);
        double total_time = 0.0;
        int count = 0;

        for (const auto &entry : fs::directory_iterator(inpath)) {
            if (!entry.is_regular_file()) continue;
            string file = entry.path().string();
            Mat img = imread(file, IMREAD_UNCHANGED);
            if (img.empty()) continue;

            auto t0 = steady_clock::now();
            Mat dst;
            if (mode == "gaussian")
                dst = serial_gaussian_blur(img, 5, 1.2);
            else if (mode == "histeq")
                dst = (img.channels() == 1) ? serial_hist_equalize_gray(img)
                                            : serial_hist_equalize_color(img);
            else {
                cerr << "Unknown mode: " << mode << endl;
                return 1;
            }
            auto t1 = steady_clock::now();
            double ms = duration<double, milli>(t1 - t0).count();
            total_time += ms;
            count++;

            double psnr = compute_psnr(img, dst);
            cout << entry.path().filename() << " | Time: " << ms << " ms | PSNR: " << psnr << " dB\n";

            string outname = (outpath + "/out_" + entry.path().filename().string());
            imwrite(outname, dst);
        }

        cout << "\nProcessed " << count << " images.\n";
        cout << "Total time: " << total_time << " ms\n";
        cout << "Average time per image: " << (total_time / count) << " ms\n";
        return 0;
    }

    // Single image mode
    Mat img = imread(inpath, IMREAD_UNCHANGED);
    if (img.empty()) {
        cerr << "Error: could not open input image: " << inpath << endl;
        return 1;
    }

    Mat dst;
    if (mode == "gaussian") {
        int ksize = (argc >= 5) ? stoi(argv[4]) : 5;
        double sigma = (argc >= 6) ? stod(argv[5]) : 1.0;
        if (ksize % 2 == 0) ksize++;
        cout << "Gaussian blur | ksize=" << ksize << " sigma=" << sigma << endl;
        auto t0 = steady_clock::now();
        dst = serial_gaussian_blur(img, ksize, sigma);
        auto t1 = steady_clock::now();
        double ms = duration<double, milli>(t1 - t0).count();
        cout << "Time (serial Gaussian): " << ms << " ms\n";
    } 
    else if (mode == "histeq") {
        cout << "Histogram Equalization...\n";
        auto t0 = steady_clock::now();
        dst = (img.channels() == 1) ? serial_hist_equalize_gray(img)
                                    : serial_hist_equalize_color(img);
        auto t1 = steady_clock::now();
        double ms = duration<double, milli>(t1 - t0).count();
        cout << "Time (serial HistEq): " << ms << " ms\n";
    } 
    else {
        cerr << "Unknown mode: " << mode << endl;
        print_usage(argv[0]);
        return 1;
    }

    imwrite(outpath, dst);
    cout << "Wrote: " << outpath << endl;

    double psnr = compute_psnr(img, dst);
    cout << "PSNR (original vs output): " << psnr << " dB\n";
    return 0;
}
