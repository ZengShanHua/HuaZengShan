// greybox.cpp — 《深夜面馆》灰盒运镜预演
// 轻量软件光栅渲染器（无第三方依赖）：色块场景 + 两条程序化镜头路径。
// C++ 本身不带 3D 建模工具，所以这里手写一个极简“Three.js 式”渲染器，
// 思路与教程一致：先用低保真色块把动作和运镜演一遍，确认镜头再出成片。
//
// 输出: <outDir>/shot1_%04d.ppm 与 shot2_%04d.ppm（各 120 帧, 640x360, 24fps）
// 编译: g++ -O2 -o greybox greybox.cpp

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct Vec3 { double x, y, z; };
static Vec3 v3(double x, double y, double z) { return {x, y, z}; }
static Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
static Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
static Vec3 operator*(Vec3 a, double s) { return {a.x*s, a.y*s, a.z*s}; }
static double dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static Vec3 cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
static Vec3 norm(Vec3 a) { double l = std::sqrt(dot(a, a)); return a * (1.0 / l); }

struct RGB { double r, g, b; };
static RGB rgb(double r, double g, double b) { return {r, g, b}; }
static RGB operator*(RGB c, double s) { return {c.r*s, c.g*s, c.b*s}; }
static RGB operator+(RGB a, RGB b) { return {a.r+b.r, a.g+b.g, a.b+b.b}; }
static RGB lerpC(RGB a, RGB b, double t) { return a * (1.0 - t) + b * t; }

// ---------- 场景图元 ----------
struct Box   { Vec3 c, h; RGB color; bool emissive; };                       // 长方体色块
struct Prism { Vec3 c; double r, hh; RGB side, top; bool emissive; };        // 九棱柱（碗/灯罩）

struct Scene {
    RGB bgTop, bgBot;          // 背景纵向渐变
    Vec3 lightDir;             // 指向光源的方向
    double fogStart, fogEnd, fogMax;
    std::vector<Box> boxes;
    std::vector<Prism> prisms;
};

struct CamState { Vec3 eye, target; double fovY; };

// ---------- 帧缓冲与光栅化（z-buffer，透视校正深度 1/z） ----------
struct Framebuffer {
    int W, H;
    std::vector<double> zbuf;              // 存 1/深度，越大越近
    std::vector<unsigned char> px;
    const Scene* sc = nullptr;

    Framebuffer(int w, int h) : W(w), H(h), zbuf(w * h, 0.0), px(w * h * 3, 0) {}

    RGB bgAt(int y) const { return lerpC(sc->bgTop, sc->bgBot, (double)y / (H - 1)); }

    void clear() {
        for (int y = 0; y < H; ++y) {
            RGB c = bgAt(y);
            for (int x = 0; x < W; ++x) {
                int i = (y * W + x) * 3;
                px[i]   = (unsigned char)std::min(255.0, std::max(0.0, c.r * 255.0));
                px[i+1] = (unsigned char)std::min(255.0, std::max(0.0, c.g * 255.0));
                px[i+2] = (unsigned char)std::min(255.0, std::max(0.0, c.b * 255.0));
                zbuf[y * W + x] = 0.0;
            }
        }
    }

    // 一个屏幕空间三角形：顶点坐标 + 各自 1/深度 + 平面着色色
    void tri(double ax, double ay, double ia,
             double bx, double by, double ib,
             double cx, double cy, double ic, RGB color) {
        double minX = std::max(0.0, std::floor(std::min(ax, std::min(bx, cx))));
        double maxX = std::min(W - 1.0, std::ceil(std::max(ax, std::max(bx, cx))));
        double minY = std::max(0.0, std::floor(std::min(ay, std::min(by, cy))));
        double maxY = std::min(H - 1.0, std::ceil(std::max(ay, std::max(by, cy))));
        if (maxX < minX || maxY < minY) return;
        double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (std::fabs(area) < 1e-9) return;
        for (int y = (int)minY; y <= (int)maxY; ++y) {
            for (int x = (int)minX; x <= (int)maxX; ++x) {
                double px_ = x + 0.5, py_ = y + 0.5;
                double w0 = (bx - px_) * (cy - py_) - (by - py_) * (cx - px_); // 权重→a
                double w1 = (cx - px_) * (ay - py_) - (cy - py_) * (ax - px_); // 权重→b
                double w2 = (ax - px_) * (by - py_) - (ay - py_) * (bx - px_); // 权重→c
                bool inside = (w0 >= 0 && w1 >= 0 && w2 >= 0) || (w0 <= 0 && w1 <= 0 && w2 <= 0);
                if (!inside) continue;
                double invd = (w0 * ia + w1 * ib + w2 * ic) / area;
                int idx = y * W + x;
                if (invd <= zbuf[idx]) continue;
                zbuf[idx] = invd;
                double d = 1.0 / invd;
                double ft = (d - sc->fogStart) / (sc->fogEnd - sc->fogStart);
                ft = std::max(0.0, std::min(1.0, ft)) * sc->fogMax;
                RGB c = lerpC(color, bgAt(y), ft);
                int i = idx * 3;
                px[i]   = (unsigned char)std::min(255.0, std::max(0.0, c.r * 255.0));
                px[i+1] = (unsigned char)std::min(255.0, std::max(0.0, c.g * 255.0));
                px[i+2] = (unsigned char)std::min(255.0, std::max(0.0, c.b * 255.0));
            }
        }
    }
};

// ---------- 相机与绘制 ----------
struct Rasterizer {
    Framebuffer* fb = nullptr;
    Vec3 eye, fwd, right, upv;
    double focal;
    int W, H;

    void setup(const CamState& cam, int w, int h) {
        W = w; H = h;
        eye = cam.eye;
        fwd = norm(cam.target - cam.eye);
        right = norm(cross(fwd, v3(0, 1, 0)));
        upv = cross(right, fwd);
        focal = (H / 2.0) / std::tan(cam.fovY * 0.5 * M_PI / 180.0);
    }

    bool project(Vec3 p, double& sx, double& sy, double& d) const {
        Vec3 rel = p - eye;
        double x = dot(rel, right), y = dot(rel, upv), z = dot(rel, fwd);
        if (z < 0.06) return false;
        d = z;
        sx = W / 2.0 + x / z * focal;
        sy = H / 2.0 - y / z * focal;
        return true;
    }

    void face(Vec3 a, Vec3 b, Vec3 c, RGB color) {
        double ax, ay, ad, bx, by, bd, cx, cy, cd;
        if (!project(a, ax, ay, ad) || !project(b, bx, by, bd) || !project(c, cx, cy, cd)) return;
        fb->tri(ax, ay, 1.0 / ad, bx, by, 1.0 / bd, cx, cy, 1.0 / cd, color);
    }
};

static RGB shade(const Scene& sc, RGB base, Vec3 n, bool emissive) {
    if (emissive) return base;
    double diff = std::max(0.0, dot(n, sc.lightDir));
    return base * (0.34 + 0.72 * diff);
}

static void drawBox(const Scene& sc, Rasterizer& rz, const Box& b) {
    Vec3 v[8];
    for (int i = 0; i < 8; ++i)
        v[i] = b.c + v3((i & 1) ? b.h.x : -b.h.x, (i & 2) ? b.h.y : -b.h.y, (i & 4) ? b.h.z : -b.h.z);
    static const int  F[6][4]  = {{0,1,5,4},{2,3,7,6},{0,2,6,4},{1,3,7,5},{0,1,3,2},{4,5,7,6}};
    static const Vec3 FN[6]    = {{0,-1,0},{0,1,0},{-1,0,0},{1,0,0},{0,0,-1},{0,0,1}};
    for (int f = 0; f < 6; ++f) {
        Vec3 n = FN[f];
        Vec3 fc = b.c + v3(n.x * b.h.x, n.y * b.h.y, n.z * b.h.z);
        if (dot(n, rz.eye - fc) <= 1e-4) continue;   // 背面剔除
        RGB col = shade(sc, b.color, n, b.emissive);
        const int* q = F[f];
        rz.face(v[q[0]], v[q[1]], v[q[2]], col);
        rz.face(v[q[0]], v[q[2]], v[q[3]], col);
    }
}

static void drawPrism(const Scene& sc, Rasterizer& rz, const Prism& p) {
    const int N = 9;
    Vec3 lo[N], hi[N];
    for (int i = 0; i < N; ++i) {
        double a = i * 2.0 * M_PI / N;
        Vec3 dir = v3(std::cos(a), 0, std::sin(a));
        lo[i] = p.c + dir * p.r - v3(0, p.hh, 0);
        hi[i] = p.c + dir * p.r + v3(0, p.hh, 0);
    }
    for (int i = 0; i < N; ++i) {                     // 侧面
        int j = (i + 1) % N;
        Vec3 e = lo[j] - lo[i];
        Vec3 n = norm(v3(e.z, 0, -e.x));
        Vec3 fc = (lo[i] + lo[j] + hi[i] + hi[j]) * 0.25;
        if (dot(n, rz.eye - fc) <= 1e-4) continue;
        RGB col = shade(sc, p.side, n, p.emissive);
        rz.face(lo[i], lo[j], hi[j], col);
        rz.face(lo[i], hi[j], hi[i], col);
    }
    Vec3 ct = p.c + v3(0, p.hh, 0);                   // 顶面
    if (rz.eye.y > ct.y) {
        RGB col = shade(sc, p.top, v3(0, 1, 0), p.emissive);
        for (int i = 0; i < N; ++i) { int j = (i + 1) % N; rz.face(ct, hi[i], hi[j], col); }
    }
}

// ---------- 镜头路径 ----------
static double smooth(double t) { return t * t * (3.0 - 2.0 * t); }
static Vec3 lerpV(Vec3 a, Vec3 b, double t) { return a + (b - a) * t; }

static CamState camShot1(double t) {   // 雨街推近：前推 9m、下降 1.5m，落幅灯笼
    double s = smooth(t);
    Vec3 eye = lerpV(v3(0.0, 3.4, 13.5), v3(0.5, 1.8, 4.3), s);
    Vec3 tgt = lerpV(v3(0.0, 2.3, 6.0), v3(1.1, 1.55, 0.35), s);
    return {eye, tgt, 55.0};
}

static CamState camShot2(double t) {   // 汤面环绕：35°→150°，轻微上升
    double s = smooth(t);
    double a = (35.0 + 115.0 * s) * M_PI / 180.0;
    double r = 1.5 - 0.15 * s;
    double y = 1.5 + 0.45 * s;
    Vec3 axis = v3(0, 0, -0.4);
    Vec3 eye = axis + v3(std::cos(a) * r, 0, std::sin(a) * r);
    eye.y = y;
    return {eye, v3(0, 1.05, -0.4), 50.0};
}

// ---------- 场景 1：雨夜窄街 ----------
static Scene buildShot1() {
    Scene s;
    s.bgTop = rgb(0.10, 0.12, 0.17);
    s.bgBot = rgb(0.16, 0.19, 0.24);
    s.lightDir = norm(v3(0.35, 0.85, 0.5));
    s.fogStart = 10; s.fogEnd = 26; s.fogMax = 0.55;
    auto B = [&](double x, double y, double z, double hx, double hy, double hz, RGB c, bool e = false) {
        s.boxes.push_back({v3(x, y, z), v3(hx, hy, hz), c, e});
    };
    // 地面 / 街道 / 人行道
    B(0, -0.5, 7, 10, 0.5, 12, rgb(0.22, 0.25, 0.30));
    B(-2.8, 0.04, 7, 0.7, 0.04, 12, rgb(0.27, 0.31, 0.37));
    B( 2.8, 0.04, 7, 0.7, 0.04, 12, rgb(0.27, 0.31, 0.37));
    // 两侧建筑（左）
    B(-4.6, 2.6, 1.0, 1.4, 2.6, 1.7, rgb(0.17, 0.20, 0.26));
    B(-4.6, 3.8, 4.6, 1.4, 3.8, 1.7, rgb(0.20, 0.23, 0.30));
    B(-4.6, 3.0, 8.2, 1.4, 3.0, 1.7, rgb(0.16, 0.19, 0.24));
    B(-4.6, 4.4, 11.8, 1.4, 4.4, 1.7, rgb(0.21, 0.25, 0.32));
    // 两侧建筑（右）
    B(4.6, 3.4, 2.8, 1.4, 3.4, 1.7, rgb(0.19, 0.22, 0.29));
    B(4.6, 2.8, 6.4, 1.4, 2.8, 1.7, rgb(0.16, 0.19, 0.25));
    B(4.6, 4.0, 10.0, 1.4, 4.0, 1.7, rgb(0.20, 0.24, 0.31));
    // 霓虹灯条（青 / 粉）
    B(-3.18, 2.6, 4.6, 0.02, 0.45, 0.8, rgb(0.20, 0.85, 1.00), true);
    B( 3.18, 2.2, 6.4, 0.02, 0.60, 0.5, rgb(1.00, 0.35, 0.65), true);
    B( 3.18, 3.0, 10.0, 0.02, 0.35, 0.9, rgb(0.55, 0.75, 1.00), true);
    // 街尾面馆
    B(0.9, 1.5, -1.0, 2.3, 1.5, 1.1, rgb(0.30, 0.26, 0.22));           // 店体
    B(0.5, 1.0, 0.12, 0.85, 0.95, 0.03, rgb(1.00, 0.62, 0.30), true);  // 门口暖光
    B(0.5, 2.15, 0.13, 0.85, 0.26, 0.025, rgb(0.65, 0.20, 0.16));      // 暖帘
    B(0.5, 2.75, 0.12, 1.2, 0.16, 0.03, rgb(1.00, 0.45, 0.25), true);  // 店招灯
    B(1.55, 2.1, 0.3, 0.17, 0.21, 0.15, rgb(1.00, 0.45, 0.15), true);  // 灯笼（落幅焦点，紧贴门口右上）
    B(0.7, 0.015, 1.3, 1.7, 0.015, 1.5, rgb(0.45, 0.28, 0.15), true);  // 门口湿地暖光
    // 自动贩卖机
    B(3.0, 0.9, 2.6, 0.55, 0.9, 0.42, rgb(0.45, 0.12, 0.12));
    B(2.42, 1.05, 2.6, 0.02, 0.62, 0.30, rgb(0.95, 0.35, 0.30), true);
    return s;
}

// 行人（身体 + 头 + 伞），沿右侧人行道走向面馆
static std::vector<Box> personBoxes(double sec) {
    double t = std::min(1.0, sec / 5.0), s = smooth(t);
    double z = 7.5 - 5.6 * s, x = 2.35;
    return {
        {v3(x, 0.82, z), v3(0.20, 0.62, 0.14), rgb(0.14, 0.18, 0.28), false},
        {v3(x, 1.55, z), v3(0.12, 0.12, 0.12), rgb(0.75, 0.55, 0.42), false},
        {v3(x, 1.86, z), v3(0.55, 0.035, 0.55), rgb(0.25, 0.30, 0.42), false},
    };
}

// ---------- 场景 2：面馆内 ----------
static Scene buildShot2() {
    Scene s;
    s.bgTop = rgb(0.13, 0.10, 0.08);
    s.bgBot = rgb(0.20, 0.14, 0.10);
    s.lightDir = norm(v3(-0.3, 0.85, 0.5));
    s.fogStart = 3.5; s.fogEnd = 9; s.fogMax = 0.35;
    auto B = [&](double x, double y, double z, double hx, double hy, double hz, RGB c, bool e = false) {
        s.boxes.push_back({v3(x, y, z), v3(hx, hy, hz), c, e});
    };
    // 地板与墙
    B(0, -0.25, 0, 6, 0.25, 6, rgb(0.28, 0.21, 0.15));
    B(0, 2.5, -3.3, 6, 2.5, 0.2, rgb(0.26, 0.20, 0.15));
    B(-3.3, 2.5, 0, 0.2, 2.5, 6, rgb(0.20, 0.15, 0.11));
    B( 3.3, 2.5, 0, 0.2, 2.5, 6, rgb(0.20, 0.15, 0.11));
    // 吧台后：层架、瓶罐、暖光条
    B(0, 1.7, -2.95, 2.3, 0.10, 0.05, rgb(1.00, 0.65, 0.35), true);
    B(-1.2, 1.35, -2.8, 0.8, 0.07, 0.25, rgb(0.35, 0.25, 0.18));
    B( 1.0, 2.10, -2.8, 0.9, 0.07, 0.25, rgb(0.35, 0.25, 0.18));
    B(-1.5, 1.55, -2.8, 0.06, 0.14, 0.06, rgb(0.50, 0.60, 0.50));
    B(-0.9, 1.60, -2.8, 0.07, 0.19, 0.07, rgb(0.70, 0.50, 0.30));
    B( 0.8, 2.35, -2.8, 0.06, 0.15, 0.06, rgb(0.45, 0.55, 0.65));
    B( 1.3, 2.30, -2.8, 0.08, 0.10, 0.08, rgb(0.75, 0.55, 0.35));
    // 吊灯（发光灯罩 + 灯线）
    s.prisms.push_back({v3(-1.1, 2.45, -1.3), 0.16, 0.14, rgb(1.00, 0.72, 0.45), rgb(1.00, 0.80, 0.55), true});
    s.prisms.push_back({v3( 1.15, 2.25, -1.7), 0.16, 0.14, rgb(1.00, 0.72, 0.45), rgb(1.00, 0.80, 0.55), true});
    B(-1.1, 3.2, -1.3, 0.015, 0.6, 0.015, rgb(0.10, 0.09, 0.08));
    B( 1.15, 3.0, -1.7, 0.015, 0.55, 0.015, rgb(0.10, 0.09, 0.08));
    // 吧台、凳子、碗、筷子、小碟、布巾
    B(0, 0.45, -0.4, 2.6, 0.45, 0.75, rgb(0.42, 0.27, 0.16));
    B(-1.35, 0.3, 0.75, 0.26, 0.3, 0.26, rgb(0.33, 0.22, 0.14));
    B( 1.35, 0.3, 0.75, 0.26, 0.3, 0.26, rgb(0.33, 0.22, 0.14));
    s.prisms.push_back({v3(0, 1.07, -0.4), 0.52, 0.17, rgb(0.91, 0.87, 0.80), rgb(0.55, 0.28, 0.10), false});
    B(0.78, 0.92, -0.12, 0.5, 0.02, 0.045, rgb(0.78, 0.62, 0.40));
    s.prisms.push_back({v3(-0.85, 0.955, -0.55), 0.26, 0.055, rgb(0.85, 0.82, 0.75), rgb(0.60, 0.25, 0.18), false});
    B(1.05, 0.93, 0.1, 0.18, 0.03, 0.14, rgb(0.85, 0.85, 0.82));
    return s;
}

// 蒸汽：6 个上升渐隐的浅色块（颜色预先向背景混合，模拟透明）
static std::vector<Box> steamBoxes(double sec) {
    std::vector<Box> out;
    static const double phase[7] = {0.0, 0.14, 0.29, 0.43, 0.57, 0.71, 0.86};
    const double P = 2.4;
    RGB bgm = rgb(0.165, 0.12, 0.09);
    for (int i = 0; i < 7; ++i) {
        double life = std::fmod(sec + phase[i] * P, P) / P;
        double op = std::sin(M_PI * life) * 0.85;
        double y = 1.30 + life * 1.15;
        double x = std::sin(life * 5.0 + i * 1.7) * 0.12 * life + (i % 2 ? 0.10 : -0.08);
        double z = -0.4 + std::cos(life * 4.0 + i) * 0.08;
        double sz = 0.07 + life * 0.09;
        RGB c = lerpC(bgm, rgb(0.92, 0.95, 1.0), op);
        out.push_back({v3(x, y, z), v3(sz, sz, sz), c, true});
    }
    return out;
}

// ---------- 逐帧渲染 ----------
static void renderShot(const Scene& base, std::vector<Box> (*dyn)(double),
                       CamState (*cam)(double), const char* prefix, const std::string& outDir) {
    const int W = 960, H = 540, FRAMES = 120;   // 960x540：满足视频参考最小像素要求
    Framebuffer fb(W, H);
    for (int f = 0; f < FRAMES; ++f) {
        double t = f / (double)(FRAMES - 1);
        double sec = f / 24.0;
        Scene sc = base;
        if (dyn) { std::vector<Box> d = dyn(sec); for (const auto& b : d) sc.boxes.push_back(b); }
        fb.sc = &sc;
        fb.clear();
        Rasterizer rz;
        rz.fb = &fb;
        rz.setup(cam(t), W, H);
        for (const auto& b : sc.boxes) drawBox(sc, rz, b);
        for (const auto& p : sc.prisms) drawPrism(sc, rz, p);
        char path[512];
        snprintf(path, sizeof path, "%s/%s_%04d.ppm", outDir.c_str(), prefix, f);
        FILE* fp = fopen(path, "wb");
        if (!fp) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
        fprintf(fp, "P6\n%d %d\n255\n", W, H);
        fwrite(fb.px.data(), 1, fb.px.size(), fp);
        fclose(fp);
        if (f % 24 == 0) printf("%s frame %d/120\n", prefix, f);
    }
}

int main(int argc, char** argv) {
    std::string outDir = argc > 1 ? argv[1] : ".";
    Scene s1 = buildShot1();
    renderShot(s1, personBoxes, camShot1, "shot1", outDir);
    Scene s2 = buildShot2();
    renderShot(s2, steamBoxes, camShot2, "shot2", outDir);
    printf("done: %s\n", outDir.c_str());
    return 0;
}
