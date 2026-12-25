// greybox.cpp — 《猫咪的"冰淇淋"》灰盒运镜预演（日系动漫喜剧短片）
// 复用《深夜面馆》的轻量软件光栅渲染器（无第三方依赖），场景换成动漫客厅：
// 橘猫 + 旋涡"冰淇淋" + 苍蝇伏笔 + 猫砂盆真相。
//
// 输出: <outDir>/shot1_%04d.ppm 与 shot2_%04d.ppm（各 120 帧, 960x540, 24fps）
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
struct Prism { Vec3 c; double r, hh; RGB side, top; bool emissive; };        // 九棱柱（盘/旋涡/花盆）

struct Scene {
    RGB bgTop, bgBot;
    Vec3 lightDir;
    double fogStart, fogEnd, fogMax;
    std::vector<Box> boxes;
    std::vector<Prism> prisms;
};

struct CamState { Vec3 eye, target; double fovY; };

// ---------- 帧缓冲与光栅化（z-buffer，透视校正深度 1/z） ----------
struct Framebuffer {
    int W, H;
    std::vector<double> zbuf;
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
                double w0 = (bx - px_) * (cy - py_) - (by - py_) * (cx - px_);
                double w1 = (cx - px_) * (ay - py_) - (cy - py_) * (ax - px_);
                double w2 = (ax - px_) * (by - py_) - (ay - py_) * (bx - px_);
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
    return base * (0.40 + 0.66 * diff);   // 动漫风：打光更平、更亮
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
        if (dot(n, rz.eye - fc) <= 1e-4) continue;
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
    for (int i = 0; i < N; ++i) {
        int j = (i + 1) % N;
        Vec3 e = lo[j] - lo[i];
        Vec3 n = norm(v3(e.z, 0, -e.x));
        Vec3 fc = (lo[i] + lo[j] + hi[i] + hi[j]) * 0.25;
        if (dot(n, rz.eye - fc) <= 1e-4) continue;
        RGB col = shade(sc, p.side, n, p.emissive);
        rz.face(lo[i], lo[j], hi[j], col);
        rz.face(lo[i], hi[j], hi[i], col);
    }
    Vec3 ct = p.c + v3(0, p.hh, 0);
    if (rz.eye.y > ct.y) {
        RGB col = shade(sc, p.top, v3(0, 1, 0), p.emissive);
        for (int i = 0; i < N; ++i) { int j = (i + 1) % N; rz.face(ct, hi[i], hi[j], col); }
    }
}

// ---------- 镜头路径 ----------
static double smooth(double t) { return t * t * (3.0 - 2.0 * t); }
static Vec3 lerpV(Vec3 a, Vec3 b, double t) { return a + (b - a) * t; }

static CamState camShot1(double t) {   // 发现"美食"：全景推近到猫脸+旋涡
    double s = smooth(t);
    Vec3 eye = lerpV(v3(2.9, 1.75, 3.1), v3(1.15, 0.68, 1.58), s);
    Vec3 tgt = lerpV(v3(-0.1, 0.65, 0.25), v3(0.12, 0.38, 0.33), s);
    return {eye, tgt, 50.0};
}

static CamState camShot2(double t) {   // 开吃与真相：环绕上升，收尾带到猫砂盆
    double s = smooth(t);
    double a = (20.0 + 85.0 * s) * M_PI / 180.0;
    double r = 1.9 - 0.2 * s;
    double y = 0.65 + 0.25 * s;
    Vec3 c = v3(0.1, 0.30, 0.33);
    Vec3 eye = c + v3(std::cos(a) * r, 0, std::sin(a) * r);
    eye.y = y;
    return {eye, c, 50.0};
}

// ---------- 场景 1：明亮客厅 · 发现"冰淇淋" ----------
static Scene buildShot1() {
    Scene s;
    s.bgTop = rgb(0.94, 0.92, 0.88);
    s.bgBot = rgb(0.86, 0.83, 0.78);
    s.lightDir = norm(v3(0.3, 0.9, 0.5));
    s.fogStart = 4; s.fogEnd = 11; s.fogMax = 0.25;
    auto B = [&](double x, double y, double z, double hx, double hy, double hz, RGB c, bool e = false) {
        s.boxes.push_back({v3(x, y, z), v3(hx, hy, hz), c, e});
    };
    // 地板 / 后墙 / 窗户与阳光
    B(0, -0.25, 0, 7, 0.25, 7, rgb(0.72, 0.55, 0.38));
    B(0, 2.5, -3.3, 7, 2.5, 0.2, rgb(0.88, 0.84, 0.78));
    B(-1.8, 2.2, -3.15, 0.9, 0.9, 0.05, rgb(1.00, 0.97, 0.85), true);
    B(-1.8, 2.2, -3.10, 0.05, 0.95, 0.02, rgb(0.80, 0.74, 0.66));
    B(-1.8, 2.2, -3.10, 0.95, 0.05, 0.02, rgb(0.80, 0.74, 0.66));
    B(0.4, 0.006, 0.4, 1.3, 0.006, 1.0, rgb(1.00, 0.94, 0.72), true);
    // 薄荷绿圆地毯
    s.prisms.push_back({v3(0, 0.02, 0.4), 1.15, 0.02, rgb(0.58, 0.78, 0.68), rgb(0.66, 0.85, 0.75), false});
    // 沙发（左）与绿植（右）
    B(-2.7, 0.45, -1.4, 1.0, 0.45, 0.7, rgb(0.95, 0.55, 0.50));
    B(-2.7, 1.05, -1.95, 1.0, 0.55, 0.16, rgb(0.95, 0.55, 0.50));
    s.prisms.push_back({v3(2.7, 0.25, -1.9), 0.30, 0.25, rgb(0.80, 0.45, 0.30), rgb(0.84, 0.50, 0.34), false});
    B(2.7, 0.95, -1.9, 0.38, 0.45, 0.38, rgb(0.35, 0.65, 0.40));
    B(2.7, 1.35, -1.75, 0.22, 0.25, 0.22, rgb(0.42, 0.72, 0.45));
    // 橘猫（蹲坐，朝 +x 盯着"冰淇淋"）
    B(-0.78, 0.30, 0.30, 0.34, 0.30, 0.26, rgb(0.92, 0.60, 0.28));   // 身体
    B(-0.40, 0.64, 0.30, 0.17, 0.15, 0.16, rgb(0.92, 0.60, 0.28));   // 头
    B(-0.32, 0.81, 0.19, 0.05, 0.07, 0.05, rgb(0.85, 0.52, 0.22));   // 左耳
    B(-0.32, 0.81, 0.41, 0.05, 0.07, 0.05, rgb(0.85, 0.52, 0.22));   // 右耳
    B(-0.205, 0.67, 0.24, 0.012, 0.045, 0.04, rgb(1.0, 1.0, 1.0), true);  // 亮晶晶左眼
    B(-0.205, 0.67, 0.36, 0.012, 0.045, 0.04, rgb(1.0, 1.0, 1.0), true);  // 亮晶晶右眼
    B(-0.50, 0.07, 0.22, 0.08, 0.07, 0.07, rgb(0.95, 0.85, 0.72));   // 左前爪
    B(-0.50, 0.07, 0.38, 0.08, 0.07, 0.07, rgb(0.95, 0.85, 0.72));   // 右前爪
    B(-1.14, 0.16, 0.30, 0.05, 0.16, 0.05, rgb(0.85, 0.52, 0.22));   // 尾巴下段
    B(-1.14, 0.35, 0.40, 0.05, 0.05, 0.12, rgb(0.85, 0.52, 0.22));   // 尾巴上段
    // 白盘 + "巧克力冰淇淋"（三层旋涡，真相成谜）
    s.prisms.push_back({v3(0.50, 0.025, 0.35), 0.30, 0.015, rgb(0.95, 0.95, 0.94), rgb(0.97, 0.97, 0.96), false});
    s.prisms.push_back({v3(0.50, 0.09, 0.35), 0.20, 0.05, rgb(0.52, 0.31, 0.17), rgb(0.60, 0.37, 0.20), false});
    s.prisms.push_back({v3(0.50, 0.16, 0.35), 0.14, 0.045, rgb(0.52, 0.31, 0.17), rgb(0.60, 0.37, 0.20), false});
    s.prisms.push_back({v3(0.50, 0.215, 0.35), 0.08, 0.04, rgb(0.52, 0.31, 0.17), rgb(0.60, 0.37, 0.20), false});
    return s;
}

// 苍蝇伏笔：绕着"冰淇淋"转圈
static std::vector<Box> flyShot1(double sec) {
    double a = sec * 5.0;
    return { {v3(0.50 + std::cos(a) * 0.28, 0.55 + std::sin(a * 2.0) * 0.08, 0.35 + std::sin(a) * 0.28),
              v3(0.028, 0.028, 0.028), rgb(0.12, 0.12, 0.14), false} };
}

// ---------- 场景 2：开吃与真相 ----------
static Scene buildShot2() {
    Scene s;
    s.bgTop = rgb(0.94, 0.92, 0.88);
    s.bgBot = rgb(0.86, 0.83, 0.78);
    s.lightDir = norm(v3(0.3, 0.9, 0.5));
    s.fogStart = 4; s.fogEnd = 11; s.fogMax = 0.25;
    auto B = [&](double x, double y, double z, double hx, double hy, double hz, RGB c, bool e = false) {
        s.boxes.push_back({v3(x, y, z), v3(hx, hy, hz), c, e});
    };
    // 客厅基础（同镜头1）
    B(0, -0.25, 0, 7, 0.25, 7, rgb(0.72, 0.55, 0.38));
    B(0, 2.5, -3.3, 7, 2.5, 0.2, rgb(0.88, 0.84, 0.78));
    B(-1.8, 2.2, -3.15, 0.9, 0.9, 0.05, rgb(1.00, 0.97, 0.85), true);
    B(0.4, 0.006, 0.4, 1.3, 0.006, 1.0, rgb(1.00, 0.94, 0.72), true);
    s.prisms.push_back({v3(0, 0.02, 0.4), 1.15, 0.02, rgb(0.58, 0.78, 0.68), rgb(0.66, 0.85, 0.75), false});
    B(-2.7, 0.45, -1.4, 1.0, 0.45, 0.7, rgb(0.95, 0.55, 0.50));
    B(-2.7, 1.05, -1.95, 1.0, 0.55, 0.16, rgb(0.95, 0.55, 0.50));
    s.prisms.push_back({v3(2.7, 0.25, -1.9), 0.30, 0.25, rgb(0.80, 0.45, 0.30), rgb(0.84, 0.50, 0.34), false});
    B(2.7, 0.95, -1.9, 0.38, 0.45, 0.38, rgb(0.35, 0.65, 0.40));
    // 猫砂盆（真相道具，紧邻盘子右后方，放大保证落幅可读）
    B(1.72, 0.09, -0.02, 0.70, 0.09, 0.04, rgb(0.72, 0.75, 0.80));   // 前沿（更低，露出盆内）
    B(1.72, 0.22, -0.86, 0.70, 0.22, 0.04, rgb(0.72, 0.75, 0.80));   // 后沿
    B(1.02, 0.22, -0.44, 0.04, 0.22, 0.46, rgb(0.72, 0.75, 0.80));   // 左沿
    B(2.42, 0.22, -0.44, 0.04, 0.22, 0.46, rgb(0.72, 0.75, 0.80));   // 右沿
    B(1.72, 0.13, -0.44, 0.64, 0.015, 0.40, rgb(0.88, 0.79, 0.62));  // 猫砂
    s.prisms.push_back({v3(1.72, 0.23, -0.44), 0.28, 0.07, rgb(0.60, 0.36, 0.19), rgb(0.68, 0.43, 0.23), false});
    s.prisms.push_back({v3(1.72, 0.34, -0.44), 0.18, 0.06, rgb(0.60, 0.36, 0.19), rgb(0.68, 0.43, 0.23), false});
    // 吃食的猫（身体静态；头/耳/眼睛动态）
    B(-0.28, 0.27, 0.32, 0.32, 0.27, 0.25, rgb(0.92, 0.60, 0.28));
    B(-0.50, 0.07, 0.24, 0.08, 0.07, 0.07, rgb(0.95, 0.85, 0.72));
    B(-0.50, 0.07, 0.40, 0.08, 0.07, 0.07, rgb(0.95, 0.85, 0.72));
    B(-0.68, 0.14, 0.32, 0.05, 0.14, 0.05, rgb(0.85, 0.52, 0.22));
    // 白盘 + 快被吃完的旋涡
    s.prisms.push_back({v3(0.52, 0.025, 0.33), 0.26, 0.015, rgb(0.95, 0.95, 0.94), rgb(0.97, 0.97, 0.96), false});
    s.prisms.push_back({v3(0.52, 0.08, 0.33), 0.16, 0.045, rgb(0.52, 0.31, 0.17), rgb(0.60, 0.37, 0.20), false});
    s.prisms.push_back({v3(0.52, 0.135, 0.33), 0.10, 0.04, rgb(0.52, 0.31, 0.17), rgb(0.60, 0.37, 0.20), false});
    return s;
}

// 动态：低头咀嚼的猫头 + 眯眼 + 爱心 + 苍蝇盘旋后落下
static std::vector<Box> catEating(double sec) {
    std::vector<Box> out;
    double t = std::min(1.0, sec / 5.0);
    double bob = std::sin(sec * 2.0 * M_PI * 1.4) * 0.03;
    double hy = 0.34 + bob;
    out.push_back({v3(0.06, hy, 0.33), v3(0.17, 0.15, 0.15), rgb(0.92, 0.60, 0.28), false});           // 头（动漫大头）
    out.push_back({v3(0.10, hy + 0.21, 0.22), v3(0.06, 0.07, 0.06), rgb(0.85, 0.52, 0.22), false});    // 左耳
    out.push_back({v3(0.10, hy + 0.21, 0.44), v3(0.06, 0.07, 0.06), rgb(0.85, 0.52, 0.22), false});    // 右耳
    out.push_back({v3(0.245, hy + 0.03, 0.26), v3(0.012, 0.03, 0.035), rgb(0.20, 0.15, 0.10), false}); // 眯眼左
    out.push_back({v3(0.245, hy + 0.03, 0.40), v3(0.012, 0.03, 0.035), rgb(0.20, 0.15, 0.10), false}); // 眯眼右
    // 粉色爱心：上升渐隐
    static const double ph[5] = {0.0, 0.2, 0.4, 0.6, 0.8};
    RGB bgm = rgb(0.90, 0.875, 0.83);
    for (int i = 0; i < 5; ++i) {
        double life = std::fmod(sec / 1.6 + ph[i], 1.0);
        double op = std::sin(M_PI * life) * 0.85;
        double y = 0.62 + life * 0.85;
        double x = 0.06 + std::sin(life * 6.0 + i * 2.1) * 0.12;
        RGB c = lerpC(bgm, rgb(1.0, 0.50, 0.70), op);
        out.push_back({v3(x, y, 0.33), v3(0.07, 0.07, 0.07), c, true});
    }
    // 苍蝇：绕头盘旋，半径渐小，最后落在头顶
    if (t > 0.88) {
        out.push_back({v3(0.06, hy + 0.22, 0.30), v3(0.028, 0.028, 0.028), rgb(0.12, 0.12, 0.14), false});
    } else {
        double a = sec * 6.0;
        double r = 0.35 - 0.24 * smooth(t);
        out.push_back({v3(0.06 + std::cos(a) * r, 0.58 + std::sin(a * 2.0) * 0.06, 0.33 + std::sin(a) * r),
                       v3(0.028, 0.028, 0.028), rgb(0.12, 0.12, 0.14), false});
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
    renderShot(s1, flyShot1, camShot1, "shot1", outDir);
    Scene s2 = buildShot2();
    renderShot(s2, catEating, camShot2, "shot2", outDir);
    printf("done: %s\n", outDir.c_str());
    return 0;
}
