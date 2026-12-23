// Offline renderer for the built-in masks (called from maskmaker.py through ctypes).
// Units are centimetres; +x is image right, +y up, +z towards the camera.
// gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o librender.so render.c -lm
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int nx, ny, nz; float ox, oy, oz, h; } Grid;

static inline float tri(const float *g, const Grid *G, float x, float y, float z) {
  float fx = (x - G->ox) / G->h, fy = (y - G->oy) / G->h, fz = (z - G->oz) / G->h;
  if (fx < 0 || fy < 0 || fz < 0) return 0;
  int ix = (int)fx, iy = (int)fy, iz = (int)fz;
  if (ix >= G->nx - 1 || iy >= G->ny - 1 || iz >= G->nz - 1) return 0;
  fx -= ix; fy -= iy; fz -= iz;
  const float *p = g + ((size_t)iz * G->ny + iy) * G->nx + ix;
  size_t dy = G->nx, dz = (size_t)G->nx * G->ny;
  float a = p[0] + fx * (p[1] - p[0]), b = p[dy] + fx * (p[dy + 1] - p[dy]);
  float c = p[dz] + fx * (p[dz + 1] - p[dz]), d = p[dz + dy] + fx * (p[dz + dy + 1] - p[dz + dy]);
  a += fy * (b - a); c += fy * (d - c);
  return a + fz * (c - a);
}

// strand mass into the density grid
void vox(const float *P, int ns, int np, float w, float *g, const Grid *G) {
  for (long i = 0; i < (long)ns; i++)
    for (int k = 0; k + 1 < np; k++) {
      const float *a = P + (i * np + k) * 3, *b = a + 3;
      float x = .5f * (a[0] + b[0]), y = .5f * (a[1] + b[1]), z = .5f * (a[2] + b[2]);
      float dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
      float m = w * sqrtf(dx * dx + dy * dy + dz * dz);
      float fx = (x - G->ox) / G->h, fy = (y - G->oy) / G->h, fz = (z - G->oz) / G->h;
      int ix = (int)floorf(fx), iy = (int)floorf(fy), iz = (int)floorf(fz);
      if (ix < 0 || iy < 0 || iz < 0 || ix >= G->nx - 1 || iy >= G->ny - 1 || iz >= G->nz - 1) continue;
      fx -= ix; fy -= iy; fz -= iz;
      for (int c = 0; c < 8; c++) {
        float ww = ((c & 1) ? fx : 1 - fx) * ((c & 2) ? fy : 1 - fy) * ((c & 4) ? fz : 1 - fz);
        g[((size_t)(iz + (c >> 2)) * G->ny + iy + ((c >> 1) & 1)) * G->nx + ix + (c & 1)] += ww * m;
      }
    }
}

// light that reaches each point from each direction, through hair and the solid shell
void march(const float *P, long n, const float *D, int nd, const float *hair, const float *solid, const Grid *G,
           float start, float step, float grow, int nstep, float kh, float ks, float *out) {
#pragma omp parallel for schedule(dynamic, 2048)
  for (long i = 0; i < n; i++)
    for (int d = 0; d < nd; d++) {
      const float *v = D + d * 3;
      float t = start, st = step, s = 0;
      for (int k = 0; k < nstep && s < 7; k++) {
        float x = P[i * 3] + v[0] * t, y = P[i * 3 + 1] + v[1] * t, z = P[i * 3 + 2] + v[2] * t;
        s += st * (kh * tri(hair, G, x, y, z) + ks * tri(solid, G, x, y, z));
        t += st; st *= grow;
      }
      out[i * nd + d] = expf(-s);
    }
}

// two highlights along the strand plus soft body light; out is linear rgb
void shade_hair(const float *P, const float *N, long ns, int np, const float *alb, const float *vk, const float *Lk,
                int nk, const float *dome, const float *keyc, const float *domec, const float *sp, float *out) {
#pragma omp parallel for schedule(static)
  for (long s = 0; s < ns; s++)
    for (int k = 0; k < np; k++) {
      long i = s * np + k;
      const float *a = P + (s * np + (k > 0 ? k - 1 : 0)) * 3, *b = P + (s * np + (k < np - 1 ? k + 1 : k)) * 3;
      float t[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      float l = 1.f / (sqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) + 1e-9f);
      t[0] *= l; t[1] *= l; t[2] *= l;
      const float *n = N + i * 3;
      float kd = 0, r1 = 0, r2 = 0, vis = 0;
      for (int j = 0; j < nk; j++) {
        const float *L = Lk + j * 3;
        float v = vk[i * nk + j];
        float tl = t[0] * L[0] + t[1] * L[1] + t[2] * L[2], nl = n[0] * L[0] + n[1] * L[1] + n[2] * L[2];
        float body = .42f * sqrtf(fmaxf(0, 1 - tl * tl)) + .58f * fmaxf(0, (nl + .35f) / 1.35f);
        kd += v * body; vis += v;
        float h[3] = {L[0], L[1], L[2] + 1};
        float hl = 1.f / sqrtf(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
        for (int m = 0; m < 2; m++) {
          float sh = m ? sp[5] : sp[2];
          float q[3] = {t[0] + sh * n[0], t[1] + sh * n[1], t[2] + sh * n[2]};
          float ql = 1.f / sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
          float th = (q[0] * h[0] + q[1] * h[1] + q[2] * h[2]) * hl * ql;
          float face = fmaxf(0, fminf(1, (nl + .25f) * 1.6f));
          float e = powf(fmaxf(0, 1 - th * th), .5f * (m ? sp[4] : sp[1])) * v * face;
          if (m) r2 += e; else r1 += e;
        }
      }
      kd /= nk; r1 /= nk; r2 /= nk; vis /= nk;
      float dm = dome[i];
      for (int c = 0; c < 3; c++) {
        float A = alb[s * 3 + c];
        float deep = powf(A, 1.f + .35f * (1 - vis));  // shadows inside hair keep their colour
        out[i * 3 + c] = deep * (keyc[c] * kd + domec[c] * dm) + keyc[c] * (sp[0] * r1 + sp[3] * r2 * (A * .8f + .2f));
      }
    }
}

typedef struct { int w, h; float *z; uint16_t *rgb; uint8_t *id; } Buf;
#define ENC(v) ((uint16_t)(fminf(fmaxf((v), 0), 1.99f) * 32768.f))

// triangles with a texture; A per vertex: irradiance rgb, skin gloss, eye gloss, u, v, cap amount
void raster_mesh(const float *S, const float *A, const int *F, long nf, const float *tex, const float *gloss, int tw, int th,
                 const float *cap, const Buf *B) {
#pragma omp parallel
  {
#pragma omp for schedule(static, 1)
    for (int band = 0; band < 64; band++) {
      int y0b = (long)B->h * band / 64, y1b = (long)B->h * (band + 1) / 64;
      for (long f = 0; f < nf; f++) {
        const int *v = F + f * 3;
        const float *a = S + v[0] * 3L, *b = S + v[1] * 3L, *c = S + v[2] * 3L;
        float mny = fminf(a[1], fminf(b[1], c[1])), mxy = fmaxf(a[1], fmaxf(b[1], c[1]));
        if (mxy < y0b || mny > y1b) continue;
        float area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if (fabsf(area) < 1e-9f) continue;
        float ia = 1 / area;
        int y0 = (int)ceilf(mny - .5f), y1 = (int)floorf(mxy - .5f);
        int x0 = (int)ceilf(fminf(a[0], fminf(b[0], c[0])) - .5f), x1 = (int)floorf(fmaxf(a[0], fmaxf(b[0], c[0])) - .5f);
        if (y0 < y0b) y0 = y0b;
        if (y1 >= y1b) y1 = y1b - 1;
        if (x0 < 0) x0 = 0;
        if (x1 >= B->w) x1 = B->w - 1;
        for (int y = y0; y <= y1; y++)
          for (int x = x0; x <= x1; x++) {
            float px = x + .5f, py = y + .5f;
            float w1 = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) * ia;
            float w2 = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) * ia;
            float w0 = 1 - w1 - w2;
            if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
            float z = w0 * a[2] + w1 * b[2] + w2 * c[2];
            size_t p = (size_t)y * B->w + x;
            if (z <= B->z[p]) continue;
            float q[8];
            for (int k = 0; k < 8; k++) q[k] = w0 * A[v[0] * 8L + k] + w1 * A[v[1] * 8L + k] + w2 * A[v[2] * 8L + k];
            float u = fminf(fmaxf(q[5], 0), tw - 1.01f), vv = fminf(fmaxf(q[6], 0), th - 1.01f);
            int iu = (int)u, iv = (int)vv;
            float fu = u - iu, fv = vv - iv;
            const float *T = tex + ((size_t)iv * tw + iu) * 3, *T2 = T + (size_t)tw * 3;
            float gl = gloss[(size_t)iv * tw + iu];
            float sp = q[3] + (q[4] - q[3]) * gl;
            B->z[p] = z; B->id[p] = 1;
            for (int k = 0; k < 3; k++) {
              float t0 = T[k] + fu * (T[k + 3] - T[k]), t1 = T2[k] + fu * (T2[k + 3] - T2[k]);
              float al = t0 + fv * (t1 - t0);
              al += q[7] * (cap[k] - al);
              B->rgb[p * 3 + k] = ENC(al * q[k] + sp * (1 - q[7]));
            }
          }
      }
    }
  }
}

// a picture wrapped on a mesh, unlit: A per vertex as above; where the picture is see-through (alpha under one half) nothing is drawn
void raster_picture(const float *S, const float *A, const int *F, long nf, const float *tex, const float *gloss, int tw, int th,
                    const float *cap, const Buf *B) {
#pragma omp parallel
  {
#pragma omp for schedule(static, 1)
    for (int band = 0; band < 64; band++) {
      int y0b = (long)B->h * band / 64, y1b = (long)B->h * (band + 1) / 64;
      for (long f = 0; f < nf; f++) {
        const int *v = F + f * 3;
        const float *a = S + v[0] * 3L, *b = S + v[1] * 3L, *c = S + v[2] * 3L;
        float mny = fminf(a[1], fminf(b[1], c[1])), mxy = fmaxf(a[1], fmaxf(b[1], c[1]));
        if (mxy < y0b || mny > y1b) continue;
        float area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if (fabsf(area) < 1e-9f) continue;
        float ia = 1 / area;
        int y0 = (int)ceilf(mny - .5f), y1 = (int)floorf(mxy - .5f);
        int x0 = (int)ceilf(fminf(a[0], fminf(b[0], c[0])) - .5f), x1 = (int)floorf(fmaxf(a[0], fmaxf(b[0], c[0])) - .5f);
        if (y0 < y0b) y0 = y0b;
        if (y1 >= y1b) y1 = y1b - 1;
        if (x0 < 0) x0 = 0;
        if (x1 >= B->w) x1 = B->w - 1;
        for (int y = y0; y <= y1; y++)
          for (int x = x0; x <= x1; x++) {
            float px = x + .5f, py = y + .5f;
            float w1 = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) * ia;
            float w2 = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) * ia;
            float w0 = 1 - w1 - w2;
            if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
            float z = w0 * a[2] + w1 * b[2] + w2 * c[2];
            size_t p = (size_t)y * B->w + x;
            if (z <= B->z[p]) continue;
            float q[8];
            for (int k = 0; k < 8; k++) q[k] = w0 * A[v[0] * 8L + k] + w1 * A[v[1] * 8L + k] + w2 * A[v[2] * 8L + k];
            float u = fminf(fmaxf(q[5], 0), tw - 1.01f), vv = fminf(fmaxf(q[6], 0), th - 1.01f);
            int iu = (int)u, iv = (int)vv;
            float fu = u - iu, fv = vv - iv;
            const float *T = tex + ((size_t)iv * tw + iu) * 3, *T2 = T + (size_t)tw * 3;
            const float *G = gloss + (size_t)iv * tw + iu;
            float gl = (G[0] + fu * (G[1] - G[0])) * (1 - fv) + (G[tw] + fu * (G[tw + 1] - G[tw])) * fv;   // here: the picture's alpha
            if (gl < .5f) continue;
            gl = 0;
            float sp = q[3] + (q[4] - q[3]) * gl;
            B->z[p] = z; B->id[p] = 1;
            for (int k = 0; k < 3; k++) {
              float t0 = T[k] + fu * (T[k + 3] - T[k]), t1 = T2[k] + fu * (T2[k + 3] - T2[k]);
              float al = t0 + fv * (t1 - t0);
              al += q[7] * (cap[k] - al);
              B->rgb[p * 3 + k] = ENC(al * q[k] + sp * (1 - q[7]));
            }
          }
      }
    }
  }
}

// neck and shoulders: hide what is behind them, keep only the shadow that falls on them (alpha in rgb[0])
void raster_holdout(const float *S, const float *A, const int *F, long nf, const Buf *B) {
  for (long f = 0; f < nf; f++) {
    const int *v = F + f * 3;
    const float *a = S + v[0] * 3L, *b = S + v[1] * 3L, *c = S + v[2] * 3L;
    float area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (fabsf(area) < 1e-9f) continue;
    float ia = 1 / area;
    int y0 = (int)fmaxf(0, ceilf(fminf(a[1], fminf(b[1], c[1])) - .5f)), y1 = (int)fminf(B->h - 1, floorf(fmaxf(a[1], fmaxf(b[1], c[1])) - .5f));
    int x0 = (int)fmaxf(0, ceilf(fminf(a[0], fminf(b[0], c[0])) - .5f)), x1 = (int)fminf(B->w - 1, floorf(fmaxf(a[0], fmaxf(b[0], c[0])) - .5f));
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float px = x + .5f, py = y + .5f;
        float w1 = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) * ia;
        float w2 = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) * ia;
        float w0 = 1 - w1 - w2;
        if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
        float z = w0 * a[2] + w1 * b[2] + w2 * c[2];
        size_t p = (size_t)y * B->w + x;
        if (z <= B->z[p]) continue;
        B->z[p] = z; B->id[p] = 2;
        B->rgb[p * 3] = ENC(w0 * A[v[0]] + w1 * A[v[1]] + w2 * A[v[2]]);
      }
  }
}

// strands as flat ribbons facing the camera, z-tested per subpixel
void raster_strands(const float *S, long ns, int np, const float *C, const float *R, const Buf *B) {
#pragma omp parallel for schedule(static, 1)
  for (int band = 0; band < 32; band++) {
    int yb0 = (long)B->h * band / 32, yb1 = (long)B->h * (band + 1) / 32;
    for (long s = 0; s < ns; s++)
      for (int k = 0; k + 1 < np; k++) {
        long i = s * np + k;
        const float *a = S + i * 3, *b = a + 3, *ca = C + i * 3, *cb = ca + 3;
        float ra = R[i], rb = R[i + 1], rm = fmaxf(ra, rb) * 1.5f + 1;
        float mn = fminf(a[1], b[1]) - rm, mx = fmaxf(a[1], b[1]) + rm;
        if (mx < yb0 || mn >= yb1) continue;
        float dx = b[0] - a[0], dy = b[1] - a[1];
        if (fabsf(dy) >= fabsf(dx)) {
          if (fabsf(dy) < 1e-6f) continue;
          float g = dx / dy, sl = sqrtf(1 + g * g), idy = 1 / dy;
          int y0 = (int)ceilf(fminf(a[1], b[1]) - .5f), y1 = (int)ceilf(fmaxf(a[1], b[1]) - .5f);
          if (y0 < yb0) y0 = yb0;
          if (y1 > yb1) y1 = yb1;
          for (int y = y0; y < y1; y++) {
            float t = (y + .5f - a[1]) * idy, xc = a[0] + t * dx, hw = (ra + t * (rb - ra)) * sl, z = a[2] + t * (b[2] - a[2]);
            int x0 = (int)ceilf(xc - hw - .5f), x1 = (int)ceilf(xc + hw - .5f);
            if (x0 < 0) x0 = 0;
            if (x1 > B->w) x1 = B->w;
            uint16_t c0 = ENC(ca[0] + t * (cb[0] - ca[0])), c1 = ENC(ca[1] + t * (cb[1] - ca[1])), c2 = ENC(ca[2] + t * (cb[2] - ca[2]));
            size_t p = (size_t)y * B->w + x0;
            for (int x = x0; x < x1; x++, p++)
              if (z > B->z[p]) { B->z[p] = z; B->id[p] = 1; B->rgb[p * 3] = c0; B->rgb[p * 3 + 1] = c1; B->rgb[p * 3 + 2] = c2; }
          }
        } else {
          float g = dy / dx, sl = sqrtf(1 + g * g), idx = 1 / dx;
          int x0 = (int)ceilf(fminf(a[0], b[0]) - .5f), x1 = (int)ceilf(fmaxf(a[0], b[0]) - .5f);
          if (x0 < 0) x0 = 0;
          if (x1 > B->w) x1 = B->w;
          for (int x = x0; x < x1; x++) {
            float t = (x + .5f - a[0]) * idx, yc = a[1] + t * dy, hw = (ra + t * (rb - ra)) * sl, z = a[2] + t * (b[2] - a[2]);
            int y0 = (int)ceilf(yc - hw - .5f), y1 = (int)ceilf(yc + hw - .5f);
            if (y0 < yb0) y0 = yb0;
            if (y1 > yb1) y1 = yb1;
            uint16_t c0 = ENC(ca[0] + t * (cb[0] - ca[0])), c1 = ENC(ca[1] + t * (cb[1] - ca[1])), c2 = ENC(ca[2] + t * (cb[2] - ca[2]));
            for (int y = y0; y < y1; y++) {
              size_t p = (size_t)y * B->w + x;
              if (z > B->z[p]) { B->z[p] = z; B->id[p] = 1; B->rgb[p * 3] = c0; B->rgb[p * 3 + 1] = c1; B->rgb[p * 3 + 2] = c2; }
            }
          }
        }
      }
  }
}

// average the subpixels in linear light, soft-clip, and write straight-alpha sRGB
void resolve(const Buf *B, int ss, uint8_t *out) {
  int w = B->w / ss, h = B->h / ss;
#pragma omp parallel for schedule(static)
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      float c[3] = {0, 0, 0}, a = 0, sh = 0;
      for (int j = 0; j < ss; j++)
        for (int i = 0; i < ss; i++) {
          size_t p = (size_t)(y * ss + j) * B->w + x * ss + i;
          if (B->id[p] == 1) { a++; for (int k = 0; k < 3; k++) c[k] += B->rgb[p * 3 + k] / 32768.f; }
          else if (B->id[p] == 2) sh += B->rgb[p * 3] / 32768.f;
        }
      float al = (a + sh) / (ss * ss);
      uint8_t *o = out + ((size_t)y * w + x) * 4;
      for (int k = 0; k < 3; k++) {
        float v = al > 1e-5f ? c[k] / (ss * ss) / al : 0;
        if (v > .7f) v = .7f + .3f * (1 - expf(-(v - .7f) / .3f));
        v = v <= .0031308f ? 12.92f * v : 1.055f * powf(v, 1 / 2.4f) - .055f;
        o[k] = (uint8_t)(v * 255 + .5f);
      }
      o[3] = (uint8_t)(fminf(al, 1) * 255 + .5f);
    }
}
