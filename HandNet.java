package com.alex.nhekey;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * A small int8 network for handwriting, read straight from a memory-mapped hand.bin.
 * The features must stay identical to features() in NheKey-hand/train.py.
 */
public final class HandNet {
  private static final int G = 12, CH = 5;
  private final ByteBuffer b;
  private final int[] in, out, at;
  private final int codes;
  public final int classes;

  public HandNet(ByteBuffer data) {
    b = data.order(ByteOrder.LITTLE_ENDIAN);
    if (b.getInt(0) != 0x3257484E) throw new IllegalArgumentException("not a NHW2 file");
    int layers = b.getInt(4);
    classes = b.getInt(8);
    codes = 12;
    in = new int[layers]; out = new int[layers]; at = new int[layers];
    int p = codes + classes * 4 + ((classes + 3) & ~3);
    for (int l = 0; l < layers; l++) {
      in[l] = b.getInt(p); out[l] = b.getInt(p + 4); at[l] = p + 8;
      p += 8 + out[l] * 8 + out[l] * in[l];
      p = (p + 3) & ~3;
    }
  }

  public String text(int i) { return new String(Character.toChars(b.getInt(codes + i * 4))); }

  /** True when character i belongs to the language bit: 1 Chinese, 2 Japanese, 4 Korean. */
  public boolean has(int i, int bit) { return (b.get(codes + classes * 4 + i) & bit) != 0; }

  private static void splat(float[] f, int c, float u, float v, float w) {
    float x = u * (G - 1), y = v * (G - 1);
    int i = Math.max(0, Math.min((int) x, G - 2)), j = Math.max(0, Math.min((int) y, G - 2));
    float a = x - i, t = y - j;
    int o = c * G * G + j * G + i;
    f[o] += w * (1 - a) * (1 - t); f[o + 1] += w * a * (1 - t);
    f[o + G] += w * (1 - a) * t; f[o + G + 1] += w * a * t;
  }

  /** Each stroke is x0,y0,x1,y1,... in any units, y pointing down. */
  public static float[] features(float[][] ink) {
    float l = Float.MAX_VALUE, r = -Float.MAX_VALUE, t = Float.MAX_VALUE, bt = -Float.MAX_VALUE;
    for (float[] s : ink) for (int i = 0; i < s.length; i += 2) {
      l = Math.min(l, s[i]); r = Math.max(r, s[i]); t = Math.min(t, s[i + 1]); bt = Math.max(bt, s[i + 1]);
    }
    float size = Math.max(Math.max(r - l, bt - t), 1e-3f), cx = (l + r) / 2, cy = (t + bt) / 2;
    float[] f = new float[CH * G * G];
    for (float[] s : ink) {
      for (int i = 2; i < s.length; i += 2) {
        float u0 = (s[i - 2] - cx) / size + .5f, v0 = (s[i - 1] - cy) / size + .5f;
        float du = (s[i] - cx) / size + .5f - u0, dv = (s[i + 1] - cy) / size + .5f - v0;
        float len = (float) Math.hypot(du, dv);
        if (len <= 0) continue;
        double a = Math.atan2(dv, du) / Math.PI * 4;
        a -= Math.floor(a / 4) * 4;
        int k = (int) a; float frac = (float) a - k;
        int n = (int) Math.ceil(len * 48);
        for (int q = 0; q < n; q++) {
          float m = (q + .5f) / n;
          splat(f, k % 4, u0 + du * m, v0 + dv * m, len / n * (1 - frac));
          splat(f, (k + 1) % 4, u0 + du * m, v0 + dv * m, len / n * frac);
        }
      }
      for (int e : new int[] {0, s.length - 2})
        splat(f, 4, (s[e] - cx) / size + .5f, (s[e + 1] - cy) / size + .5f, .15f);
    }
    double sum = 0;
    for (int i = 0; i < f.length; i++) { f[i] = (float) Math.sqrt(Math.max(f[i], 0)); sum += f[i] * f[i]; }
    float k = (float) (Math.sqrt(f.length) / Math.max(Math.sqrt(sum), 1e-6));
    for (int i = 0; i < f.length; i++) f[i] *= k;
    return f;
  }

  public float[] scores(float[][] ink) {
    float[] x = features(ink);
    for (int l = 0; l < in.length; l++) {
      float[] y = new float[out[l]];
      byte[] row = new byte[in[l]];
      int w = at[l] + out[l] * 8;
      ByteBuffer view = b.duplicate();
      for (int o = 0; o < out[l]; o++) {
        view.position(w + o * in[l]); view.get(row);
        float s = 0;
        for (int i = 0; i < row.length; i++) s += row[i] * x[i];
        float v = s * b.getFloat(at[l] + o * 4) + b.getFloat(at[l] + (out[l] + o) * 4);
        y[o] = l < in.length - 1 ? Math.max(v, 0) : v;
      }
      x = y;
    }
    return x;
  }
}
