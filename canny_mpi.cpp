// Full Qt Canny Edge Detection Program with MPI (Part 2a)
// Parallelized using MPI – each process works on its image slice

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

const matrix<int, 3, 3> sobelx {{
    {-1, 0, 1},
    {-2, 0, 2},
    {-1, 0, 1}
}};

const matrix<int, 3, 3> sobely {{
    {-1, -2, -1},
    { 0,  0,  0},
    { 1,  2,  1}
}};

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
    if (rank == 0) {
        input.load("input.jpg");
        if (input.isNull()) {
            qCritical("Error loading input.jpg");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        input = input.convertToFormat(QImage::Format_Grayscale8);
    }

    // Broadcast image dimensions
    int width = 0, height = 0;
    if (rank == 0) {
        width = input.width();
        height = input.height();
    }
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Allocate memory and broadcast full image
    QByteArray raw;
    if (rank == 0) raw = QByteArray(reinterpret_cast<const char*>(input.bits()), width * height);
    QByteArray local = raw;
    if (rank != 0) local.resize(width * height);
    MPI_Bcast(local.data(), width * height, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    QImage img(reinterpret_cast<const uchar*>(local.data()), width, height, QImage::Format_Grayscale8);

    // Divide work
    int rows_per_proc = height / size;
    int y_start = rank * rows_per_proc;
    int y_end = (rank == size - 1) ? height : y_start + rows_per_proc;

    QImage slice = img.copy(0, y_start, width, y_end - y_start);
    QImage slice_result = canny(slice, 1.4, 20, 40);

    // Gather results
    QByteArray out_data;
    QByteArray slice_bytes(reinterpret_cast<const char*>(slice_result.bits()), width * (y_end - y_start));
    if (rank == 0) out_data.resize(width * height);

    MPI_Gather(slice_bytes.data(), slice_bytes.size(), MPI_UNSIGNED_CHAR,
               out_data.data(), slice_bytes.size(), MPI_UNSIGNED_CHAR,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        QImage output(reinterpret_cast<const uchar*>(out_data.data()), width, height, QImage::Format_Grayscale8);
        if (!output.save("mpi_edges.jpg")) {
            qCritical("Failed to save output image");
        } else {
            qDebug("MPI Canny edge detection complete. Output saved to mpi_edges.jpg");
        }
    }

    MPI_Finalize();
    return 0;
}

// Compile using
//      mpic++ -std=c++17 -fPIC -o canny_mpi canny_mpi.cpp `pkg-config --cflags --libs Qt5Core Qt5Gui`

// Run using
//      mpirun -np 4 ./canny_mpi