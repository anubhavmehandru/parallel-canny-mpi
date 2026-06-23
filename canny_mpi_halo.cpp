// Full Qt Canny Edge Detection Program with MPI (Part 2b: Halo Exchange)

#include <QCoreApplication>
#include <QImage>
#include <QDebug>
#include <cmath>
#include <utility>
#include <queue>
#include <array>
#include <mpi.h>
using namespace std;

template<typename T, size_t ROWS, size_t COLS>
using matrix = std::array<std::array<T, COLS>, ROWS>;

const matrix<int, 3, 3> sobelx {{{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}}};
const matrix<int, 3, 3> sobely {{{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}}};

matrix<float, 5, 5> gaussian_kernel(float sigma) {
    matrix<float, 5, 5> gauss = {};
    float sum = 0, s = 2 * sigma * sigma;
    for (int x = -2; x <= 2; x++)
        for (int y = -2; y <= 2; y++)
            sum += (gauss[x + 2][y + 2] = exp(-(x * x + y * y) / s) / s / M_PI);
    for (auto& row : gauss)
        for (auto& x : row)
            x /= sum;
    return gauss;
}

void magnitude(QImage& input, const QImage& gx, const QImage& gy) {
    int maxMag = 1;
    std::vector<std::vector<int>> mag(input.height(), std::vector<int>(input.width(), 0));
    for (int y = 0; y < input.height(); y++) {
        const quint8 *gx_line = gx.constScanLine(y);
        const quint8 *gy_line = gy.constScanLine(y);
        for (int x = 0; x < input.width(); x++) {
            int g = std::hypot(gx_line[x], gy_line[x]);
            mag[y][x] = g;
            maxMag = std::max(maxMag, g);
        }
    }
    for (int y = 0; y < input.height(); y++) {
        quint8 *line = input.scanLine(y);
        for (int x = 0; x < input.width(); x++) {
            line[x] = static_cast<quint8>((mag[y][x] * 255) / maxMag);
        }
    }
}

template<typename Kernel>
QImage convolution(const Kernel& kernel, const QImage& image) {
    int kw = kernel[0].size(), kh = kernel.size();
    int offsetx = kw / 2, offsety = kh / 2;
    QImage out(image.size(), image.format());
    float sum;
    quint8 *line;
    const quint8 *lookup_line;
    for (int y = 0; y < image.height(); y++) {
        line = out.scanLine(y);
        for (int x = 0; x < image.width(); x++) {
            sum = 0;
            for (int j = 0; j < kh; j++) {
                if (y + j < offsety || y + j >= image.height()) continue;
                lookup_line = image.constScanLine(y + j - offsety);
                for (int i = 0; i < kw; i++) {
                    if (x + i < offsetx || x + i >= image.width()) continue;
                    sum += kernel[j][i] * lookup_line[x + i - offsetx];
                }
            }
            line[x] = qBound(0x00, static_cast<int>(sum), 0xFF);
        }
    }
    return out;
}

QImage hysteresis(const QImage& image, float tmin, float tmax) {
    QImage res(image.size(), image.format());
    res.fill(0x00);
    const quint8 *original_line;
    quint8 *result_line;
    int ni, nj;
    queue<pair<int, int>> edges;
    for (int y = 1; y < res.height() - 1; y++) {
        original_line = image.constScanLine(y);
        result_line = res.scanLine(y);
        for (int x = 1; x < res.width() - 1; x++) {
            if (original_line[x] >= tmax && result_line[x] == 0x00) {
                result_line[x] = 0xFF;
                edges.push({x, y});
                while (!edges.empty()) {
                    auto [px, py] = edges.front(); edges.pop();
                    for (int j = -1; j <= 1; j++) {
                        nj = py + j;
                        if (nj < 0 || nj >= image.height()) continue;
                        original_line = image.constScanLine(nj);
                        result_line = res.scanLine(nj);
                        for (int i = -1; i <= 1; i++) {
                            ni = px + i;
                            if (ni < 0 || ni >= image.width()) continue;
                            if (original_line[ni] >= tmin && result_line[ni] == 0x00) {
                                result_line[ni] = 0xFF;
                                edges.push({ni, nj});
                            }
                        }
                    }
                }
            }
        }
    }
    return res;
}

QImage canny(const QImage& input, float sigma, float tmin, float tmax) {
    QImage res = convolution(gaussian_kernel(sigma), input);
    QImage gx = convolution(sobelx, res);
    QImage gy = convolution(sobely, res);
    magnitude(res, gx, gy);

    quint8 *line;
    const quint8 *prev_line, *next_line, *gx_line, *gy_line;
    for (int y = 1; y < res.height() - 1; y++) {
        line = res.scanLine(y);
        prev_line = res.constScanLine(y - 1);
        next_line = res.constScanLine(y + 1);
        gx_line = gx.constScanLine(y);
        gy_line = gy.constScanLine(y);
        for (int x = 1; x < res.width() - 1; x++) {
            double at = atan2(gy_line[x], gx_line[x]);
            double dir = fmod(at + M_PI, M_PI) / M_PI * 8;
            if ((1 >= dir || dir > 7) && line[x - 1] < line[x] && line[x + 1] < line[x] ||
                (1 < dir && dir <= 3) && prev_line[x - 1] < line[x] && next_line[x + 1] < line[x] ||
                (3 < dir && dir <= 5) && prev_line[x] < line[x] && next_line[x] < line[x] ||
                (5 < dir && dir <= 7) && prev_line[x + 1] < line[x] && next_line[x - 1] < line[x])
                continue;
            line[x] = 0x00;
        }
    }
    return hysteresis(res, tmin, tmax);
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    QImage input;
    int width = 0, height = 0;
    QByteArray raw;

    if (rank == 0) {
        input.load("input.jpg");
        input = input.convertToFormat(QImage::Format_Grayscale8);
        width = input.width();
        height = input.height();
        raw = QByteArray(reinterpret_cast<const char*>(input.bits()), width * height);
    }

    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

    QByteArray full_data;
    if (rank != 0) full_data.resize(width * height);
    MPI_Bcast(rank == 0 ? raw.data() : full_data.data(), width * height, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    const uchar* image_data = reinterpret_cast<const uchar*>(rank == 0 ? raw.constData() : full_data.constData());
    QImage full(image_data, width, height, QImage::Format_Grayscale8);

    int rows = height / size;
    int start = rank * rows;
    int end = (rank == size - 1) ? height : start + rows;
    int slice_height = end - start;

    int halo = 1; // one row above and below
    int slice_with_halo = slice_height + (rank > 0 ? halo : 0) + (rank < size - 1 ? halo : 0);
    int halo_start = (rank > 0 ? start - 1 : start);

    QImage slice = full.copy(0, halo_start, width, slice_with_halo);
    QImage processed = canny(slice, 1.4, 20, 40);
    QImage final = processed.copy(0, (rank > 0 ? 1 : 0), width, slice_height);

    QByteArray slice_bytes(reinterpret_cast<const char*>(final.bits()), width * slice_height);
    QByteArray out_data;
    if (rank == 0) out_data.resize(width * height);

    MPI_Gather(slice_bytes.data(), width * slice_height, MPI_UNSIGNED_CHAR,
               out_data.data(), width * slice_height, MPI_UNSIGNED_CHAR,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        QImage output(reinterpret_cast<const uchar*>(out_data.data()), width, height, QImage::Format_Grayscale8);
        output.save("halo_edges.jpg");
        qDebug("MPI halo exchange edge detection complete. Saved as halo_edges.jpg");
    }

    MPI_Finalize();
    return 0;
}

// Compile using
//      mpic++ -std=c++17 -fPIC -o canny_mpi_halo canny_mpi_halo.cpp `pkg-config --cflags --libs Qt5Core Qt5Gui`

// Run using
//      mpirun -np 4 ./canny_mpi_halo