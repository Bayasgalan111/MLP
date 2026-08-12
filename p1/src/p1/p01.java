package p1;

import javax.swing.*;
import javax.swing.border.EmptyBorder;
import java.awt.*;
import java.awt.event.*;
import java.awt.image.BufferedImage;
import java.io.*;
import java.util.*;
import java.util.List;
import javax.swing.Timer;

public class p01 extends JFrame {

    Color bgDark = new Color(24, 24, 27);      
    Color cardBg = new Color(39, 39, 42);      
    Color accentPink = new Color(244, 114, 182); 
    Color textMain = new Color(244, 244, 245);  
    Color textDim = new Color(161, 161, 170);   
    Color accentBlue = new Color(129, 140, 248);

    DrawPanel drawPanel;
    HeatmapPanel heatmapPanel;
    LossPanel lossPanel;
    JLabel resultLabel, datasetLabel, statusLabel;
    NeuralNetwork nn;
    ArrayList<Sample> dataset = new ArrayList<>();
    
    File trainFile = new File("train.csv");
    File testFile = new File("test.csv");

    public p01() {
        setTitle("Neural Network System (B, P, Z)");
        setSize(1250, 850);
        setDefaultCloseOperation(EXIT_ON_CLOSE);
        getContentPane().setBackground(bgDark);
        setLayout(new BorderLayout(20, 20));

        // 784 input, 32 hidden, 3 output (B, P, Z)
        nn = new NeuralNetwork(784, 32, 3);

        JPanel topBar = new JPanel(new FlowLayout(FlowLayout.CENTER, 10, 15));
        topBar.setBackground(cardBg);
        topBar.setBorder(BorderFactory.createMatteBorder(0, 0, 1, 0, new Color(63, 63, 70)));

        String[] btnLabels = {"Add B", "Add P", "Add Z", "Train", "Test Accuracy", "Recognize", "Clear", "Save Dataset", "Load Dataset"};
        for (String s : btnLabels) topBar.add(createStyledButton(s));
        add(topBar, BorderLayout.NORTH);

        JPanel mainContent = new JPanel(new GridLayout(1, 3, 30, 0));
        mainContent.setBackground(bgDark);
        mainContent.setBorder(new EmptyBorder(40, 40, 40, 40));

        drawPanel = new DrawPanel();
        heatmapPanel = new HeatmapPanel();
        lossPanel = new LossPanel();

        mainContent.add(createCard("DRAWING CANVAS", drawPanel));
        mainContent.add(createCard("AI PERCEPTION (28x28)", heatmapPanel));
        mainContent.add(createCard("TRAINING PROGRESS (LOSS)", lossPanel));
        add(mainContent, BorderLayout.CENTER);

        JPanel footer = new JPanel(new GridLayout(1, 3, 20, 0));
        footer.setBackground(cardBg);
        footer.setBorder(new EmptyBorder(15, 30, 15, 30));

        resultLabel = new JLabel("READY", SwingConstants.LEFT);
        resultLabel.setFont(new Font("Inter", Font.BOLD, 16));
        resultLabel.setForeground(accentPink);

        statusLabel = new JLabel("FILES: Train: 0 | Test: 0", SwingConstants.CENTER);
        statusLabel.setFont(new Font("Monospaced", Font.BOLD, 13));
        statusLabel.setForeground(accentBlue);

        datasetLabel = new JLabel("MEMORY: B:0 P:0 Z:0", SwingConstants.RIGHT);
        datasetLabel.setFont(new Font("Monospaced", Font.PLAIN, 13));
        datasetLabel.setForeground(textDim);

        footer.add(resultLabel);
        footer.add(statusLabel);
        footer.add(datasetLabel);
        add(footer, BorderLayout.SOUTH);

        refreshFileStatus();
        setVisible(true);
    }

    private JPanel createCard(String title, JPanel content) {
        JPanel card = new JPanel(new BorderLayout(0, 15));
        card.setBackground(cardBg);
        card.setBorder(new EmptyBorder(20, 20, 20, 20));
        JLabel titleLabel = new JLabel(title);
        titleLabel.setForeground(textDim);
        titleLabel.setFont(new Font("SansSerif", Font.BOLD, 11));
        JPanel wrapper = new JPanel(new GridBagLayout());
        wrapper.setOpaque(false);
        wrapper.add(content);
        card.add(titleLabel, BorderLayout.NORTH);
        card.add(wrapper, BorderLayout.CENTER);
        return card;
    }

    private JButton createStyledButton(String text) {
        JButton b = new JButton(text);
        b.setFocusPainted(false); b.setBorderPainted(false);
        b.setBackground(new Color(63, 63, 70)); b.setForeground(textMain);
        b.setFont(new Font("SansSerif", Font.BOLD, 11)); b.setCursor(new Cursor(Cursor.HAND_CURSOR));
        b.addMouseListener(new MouseAdapter() {
            public void mouseEntered(MouseEvent e) { b.setBackground(accentPink); b.setForeground(Color.BLACK); }
            public void mouseExited(MouseEvent e) { b.setBackground(new Color(63, 63, 70)); b.setForeground(textMain); }
        });
        b.addActionListener(this::handleButton);
        return b;
    }

    private void handleButton(ActionEvent e) {
        String cmd = e.getActionCommand();
        if (cmd.startsWith("Add")) {
            int label = cmd.endsWith("B") ? 0 : cmd.endsWith("P") ? 1 : 2;
            addSample(label);
        } else if (cmd.equals("Train")) trainNetwork();
        else if (cmd.equals("Recognize")) recognize();
        else if (cmd.equals("Clear")) { drawPanel.clear(); resultLabel.setText("READY"); }
        else if (cmd.equals("Test Accuracy")) testAccuracy();
        else if (cmd.equals("Save Dataset")) saveDataset();
        else if (cmd.equals("Load Dataset")) loadDataset();
    }

    double[] centerImage(double[] in) {
        double m00 = 0, m10 = 0, m01 = 0;
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                double val = in[y * 28 + x];
                m00 += val; m10 += x * val; m01 += y * val;
            }
        }
        if (m00 == 0) return in;
        int centerX = (int) (m10 / m00);
        int centerY = (int) (m01 / m00);
        int shiftX = 14 - centerX;
        int shiftY = 14 - centerY;
        double[] out = new double[784];
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                int ox = x - shiftX, oy = y - shiftY;
                if (ox >= 0 && ox < 28 && oy >= 0 && oy < 28) out[y * 28 + x] = in[oy * 28 + ox];
            }
        }
        return out;
    }

    void addSample(int label) {
        double[] pixels = centerImage(drawPanel.getPixels());
        dataset.add(new Sample(pixels, label));
        updateDatasetInfo();
        drawPanel.clear();
    }

    void recognize() {
        double[] in = centerImage(drawPanel.getPixels());
        heatmapPanel.showPixels(in);
        double[] out = nn.predict(in);
        int best = 0;
        for (int i = 1; i < 3; i++) if (out[i] > out[best]) best = i;
        
        String[] labels = {"B", "P", "Z"};
        if (out[best] < 0.75) {
            resultLabel.setText("RESULT: UNRECOGNIZED (Low Confidence)");
            resultLabel.setForeground(textDim);
        } else {
            resultLabel.setText(String.format("RESULT: %s (%.1f%%)", labels[best], out[best]*100));
            resultLabel.setForeground(accentPink);
        }
    }

    void trainNetwork() {
        if (dataset.size() < 3) return;
        new Thread(() -> {
            long startTime = System.currentTimeMillis();
            
            Timer progressTimer = new Timer(100, (ActionEvent ev) -> {
                double elapsed = (System.currentTimeMillis() - startTime) / 1000.0;
                statusLabel.setText(String.format("TRAINING: %.1fs", elapsed));
                statusLabel.setForeground(Color.ORANGE);
            });
            progressTimer.start();

            ArrayList<Sample> augmented = new ArrayList<>();
            for (Sample s : dataset) {
                augmented.add(s);
                augmented.add(new Sample(rotatePixels(s.input, 8), s.label));
                augmented.add(new Sample(rotatePixels(s.input, -8), s.label));
                augmented.add(new Sample(translate(s.input, 2, 2), s.label));
                augmented.add(new Sample(translate(s.input, -2, -2), s.label));
            }

            double lr = 0.015; int epochs = 1500;
            List<Double> lossHistory = new ArrayList<>();
            for (int e = 0; e < epochs; e++) {
                double err = 0; Collections.shuffle(augmented);
                for (Sample s : augmented) {
                    double[] t = new double[3]; t[s.label] = 1.0;
                    err += nn.train(s.input, t, lr);
                }
                if (e % 20 == 0) {
                    lossHistory.add(err / augmented.size());
                    lossPanel.setLossData(new ArrayList<>(lossHistory));
                }
            }

            progressTimer.stop();
            long duration = (System.currentTimeMillis() - startTime) / 1000;

            SwingUtilities.invokeLater(() -> {
                refreshFileStatus(); 
                statusLabel.setForeground(accentBlue);
                updateDatasetInfo();
                
                String report = String.format(
                    "--- TRAINING REPORT ---\n" +
                    "Time: %d sec\n" +
                    "Original Data: %d\n" +
                    "Augmented Total: %d\n" +
                    "Epochs: %d\n" +
                    "Learning Rate: %.3f\n" +
                    "Status: SUCCESS",
                    duration, dataset.size(), augmented.size(), epochs, lr
                );
                JOptionPane.showMessageDialog(this, report, "Training Report", JOptionPane.INFORMATION_MESSAGE);
            });
        }).start();
    }

    void testAccuracy() {
        if (!testFile.exists()) return;
        int correct = 0, total = 0;
        int[] classTotal = new int[3], classCorrect = new int[3];
        String[] labels = {"B", "P", "Z"};
        try (BufferedReader br = new BufferedReader(new FileReader(testFile))) {
            String line;
            while ((line = br.readLine()) != null) {
                String[] p = line.split(",");
                int actual = Integer.parseInt(p[0]);
                if (actual > 2) continue;
                double[] in = new double[784];
                for (int i=0; i<784; i++) in[i] = Double.parseDouble(p[i+1]);
                double[] out = nn.predict(centerImage(in));
                int pred = 0; for(int i=1; i<3; i++) if(out[i] > out[pred]) pred = i;
                if (pred == actual) { correct++; classCorrect[actual]++; }
                classTotal[actual]++; total++;
            }
            
            StringBuilder sb = new StringBuilder("--- ACCURACY REPORT ---\n\n");
            sb.append(String.format("OVERALL: %.2f%% (%d/%d)\n\n", (total > 0 ? (double)correct/total*100 : 0), correct, total));
            sb.append("CLASS BREAKDOWN:\n");
            for(int i=0; i<3; i++) {
                if(classTotal[i] > 0) {
                    sb.append(String.format("%s: %.1f%% (%d/%d)\n", labels[i], (double)classCorrect[i]/classTotal[i]*100, classCorrect[i], classTotal[i]));
                }
            }
            JOptionPane.showMessageDialog(this, sb.toString(), "Test Results", JOptionPane.INFORMATION_MESSAGE);
        } catch (Exception ex) { ex.printStackTrace(); }
    }

    void saveDataset() {
        if (dataset.isEmpty()) return;
        Collections.shuffle(dataset);
        int splitIdx = (int) (dataset.size() * 0.8);
        try {
            saveToFile(trainFile, dataset.subList(0, splitIdx));
            saveToFile(testFile, dataset.subList(splitIdx, dataset.size()));
            refreshFileStatus();
            JOptionPane.showMessageDialog(this, "Dataset Saved!");
        } catch (Exception ex) { ex.printStackTrace(); }
    }

    private void saveToFile(File file, List<Sample> data) throws Exception {
        try (PrintWriter pw = new PrintWriter(file)) {
            for (Sample s : data) {
                pw.print(s.label);
                for (double v : s.input) pw.print("," + v);
                pw.println();
            }
        }
    }

    void loadDataset() {
        dataset.clear();
        loadFromFile(trainFile); loadFromFile(testFile);
        updateDatasetInfo(); refreshFileStatus();
        JOptionPane.showMessageDialog(this, "Dataset Loaded!");
    }

    private void loadFromFile(File file) {
        if (!file.exists()) return;
        try (BufferedReader br = new BufferedReader(new FileReader(file))) {
            String l;
            while ((l = br.readLine()) != null) {
                String[] p = l.split(",");
                double[] in = new double[784];
                for (int i=0; i<784; i++) in[i] = Double.parseDouble(p[i+1]);
                dataset.add(new Sample(in, Integer.parseInt(p[0])));
            }
        } catch (Exception ex) { ex.printStackTrace(); }
    }

    void refreshFileStatus() {
        statusLabel.setText(String.format("FILES: Train: %d | Test: %d", getFileLineCount(trainFile), getFileLineCount(testFile)));
    }

    private int getFileLineCount(File file) {
        if (!file.exists()) return 0;
        int count = 0;
        try (BufferedReader br = new BufferedReader(new FileReader(file))) {
            while (br.readLine() != null) count++;
        } catch (Exception e) { return 0; }
        return count;
    }

    void updateDatasetInfo() {
        int[] c = new int[3];
        for (Sample s : dataset) if(s.label < 3) c[s.label]++;
        datasetLabel.setText(String.format("MEMORY: B:%d P:%d Z:%d", c[0], c[1], c[2]));
    }

    double[] translate(double[] in, int dx, int dy) {
        double[] out = new double[784];
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                int nx = x + dx, ny = y + dy;
                if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28) out[ny * 28 + nx] = in[y * 28 + x];
            }
        }
        return out;
    }

    double[] rotatePixels(double[] in, double angle) {
        double[] out = new double[784];
        double rad = Math.toRadians(angle), sin = Math.sin(rad), cos = Math.cos(rad);
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                double nx = (x - 14) * cos - (y - 14) * sin + 14, ny = (x - 14) * sin + (y - 14) * cos + 14;
                int ix = (int) nx, iy = (int) ny;
                if (ix >= 0 && ix < 28 && iy >= 0 && iy < 28) out[y * 28 + x] = in[iy * 28 + ix];
            }
        }
        return out;
    }

    public static void main(String[] args) { SwingUtilities.invokeLater(p01::new); }
}


class DrawPanel extends JPanel {
    BufferedImage img = new BufferedImage(280, 280, BufferedImage.TYPE_INT_RGB);
    Graphics2D g = img.createGraphics();
    DrawPanel() {
        setPreferredSize(new Dimension(280, 280)); clear();
        addMouseMotionListener(new MouseMotionAdapter() {
            public void mouseDragged(MouseEvent e) {
                g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g.setColor(Color.WHITE); g.fillOval(e.getX()-12, e.getY()-12, 24, 24); repaint();
            }
        });
    }
    void clear() { g.setColor(Color.BLACK); g.fillRect(0, 0, 280, 280); repaint(); }
    protected void paintComponent(Graphics g2) { super.paintComponent(g2); g2.drawImage(img, 0, 0, null); }
    double[] getPixels() {
        Image scaled = img.getScaledInstance(28, 28, Image.SCALE_SMOOTH);
        BufferedImage res = new BufferedImage(28, 28, BufferedImage.TYPE_BYTE_GRAY);
        res.getGraphics().drawImage(scaled, 0, 0, null);
        double[] p = new double[784];
        for (int y=0; y<28; y++) for (int x=0; x<28; x++) p[y*28+x] = (res.getRGB(x, y) & 0xFF) / 255.0;
        return p;
    }
}

class HeatmapPanel extends JPanel {
    double[] pixels;
    HeatmapPanel() { setPreferredSize(new Dimension(280, 280)); setBackground(Color.BLACK); }
    void showPixels(double[] p) { pixels = p; repaint(); }
    protected void paintComponent(Graphics g) {
        super.paintComponent(g); if (pixels == null) return;
        for (int i = 0; i < 784; i++) {
            int v = (int)(pixels[i] * 255); g.setColor(new Color(v, v, v));
            g.fillRect((i % 28) * 10, (i / 28) * 10, 10, 10);
        }
    }
}

class LossPanel extends JPanel {
    List<Double> lossData = new ArrayList<>();
    LossPanel() { setPreferredSize(new Dimension(280, 280)); setBackground(new Color(24, 24, 27)); }
    void setLossData(List<Double> data) { this.lossData = data; repaint(); }
    protected void paintComponent(Graphics g) {
        super.paintComponent(g); if (lossData.size() < 2) return;
        Graphics2D g2 = (Graphics2D) g; g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setColor(new Color(244, 114, 182));
        double maxLoss = 0; for(double d : lossData) maxLoss = Math.max(maxLoss, d);
        if (maxLoss == 0) maxLoss = 1;
        for (int i = 0; i < lossData.size() - 1; i++) {
            int x1 = i * getWidth() / lossData.size(), y1 = getHeight() - (int)(lossData.get(i) / maxLoss * getHeight() * 0.8) - 10;
            int x2 = (i + 1) * getWidth() / lossData.size(), y2 = getHeight() - (int)(lossData.get(i+1) / maxLoss * getHeight() * 0.8) - 10;
            g2.drawLine(x1, y1, x2, y2);
        }
    }
}

class NeuralNetwork {
    int in, h, out; double[][] wIH, wHO; double[] bH, bO;
    NeuralNetwork(int i, int h, int o) {
        this.in = i; this.h = h; this.out = o;
        wIH = new double[h][i]; wHO = new double[o][h]; bH = new double[h]; bO = new double[o];
        Random r = new Random();
        for (int j=0; j<h; j++) for (int k=0; k<i; k++) wIH[j][k] = r.nextGaussian() * 0.1;
        for (int j=0; j<o; j++) for (int k=0; k<h; k++) wHO[j][k] = r.nextGaussian() * 0.1;
    }
    double[] predict(double[] input) {
        double[] hid = new double[h];
        for (int i=0; i<h; i++) {
            double s = bH[i]; for(int j=0; j<in; j++) s += input[j]*wIH[i][j];
            hid[i] = 1.0 / (1.0 + Math.exp(-s));
        }
        double[] o = new double[out]; double sumExp = 0;
        for (int i=0; i<out; i++) {
            double s = bO[i]; for(int j=0; j<h; j++) s += hid[j]*wHO[i][j];
            o[i] = Math.exp(s); sumExp += o[i];
        }
        for (int i=0; i<out; i++) o[i] /= sumExp;
        return o;
    }
    double train(double[] input, double[] target, double lr) {
        double[] hid = new double[h];
        for (int i=0; i<h; i++) {
            double s = bH[i]; for(int j=0; j<in; j++) s += input[j]*wIH[i][j];
            hid[i] = 1.0 / (1.0 + Math.exp(-s));
        }
        double[] o = predict(input);
        double errSum = 0; double[] oErr = new double[out];
        for (int i=0; i<out; i++) { oErr[i] = target[i] - o[i]; errSum += Math.abs(oErr[i]); }
        double[] hErr = new double[h];
        for (int i=0; i<h; i++) {
            double err = 0; for(int j=0; j<out; j++) err += oErr[j]*wHO[j][i];
            hErr[i] = err * hid[i] * (1.0 - hid[i]);
        }
        for (int i=0; i<out; i++) { for(int j=0; j<h; j++) wHO[i][j] += lr * oErr[i] * hid[j]; bO[i] += lr * oErr[i]; }
        for (int i=0; i<h; i++) { for(int j=0; j<in; j++) wIH[i][j] += lr * hErr[i] * input[j]; bH[i] += lr * hErr[i]; }
        return errSum;
    }
}

class Sample {
    double[] input; int label;
    Sample(double[] i, int l) { this.input = i; this.label = l; }
}