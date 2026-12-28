import java.nio.ByteBuffer;
import java.nio.file.*;
import com.alex.nhekey.HandNet;
public class Check {
  public static void main(String[] a) throws Exception {
    HandNet n = new HandNet(ByteBuffer.wrap(Files.readAllBytes(Path.of(a[0]))));
    float[][] ink = {{10, 50, 90, 52}, {50, 10, 48, 60, 40, 90}};
    float[] s = n.scores(ink);
    for (float v : s) System.out.println(v);
  }
}
