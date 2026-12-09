// ============================================================
// 逆蝶AI 泥巴大模型 — 离线深度训练脚本（Node.js）
//
// 用法:
//   node train_offline.mjs [epochs] [输出文件] [继续训练的权重路径]
//
// 示例:
//   node train_offline.mjs 4                     # 从头训练 4 个 epoch，导出 pretrained.bin
//   node train_offline.mjs 6 pretrained.bin      # 从头训练 6 个 epoch
//   node train_offline.mjs 3 pretrained.bin pretrained.bin.bak   # 从旧权重继续训练
//
// 说明:
//   - 从头训练会用最新 TRAINING_DATA 重建词表（1500 字），学完整回复（长文本能力）
//   - 浏览器里实时训练太慢（完整训练需数小时），本脚本在本地 CPU 上跑，训练完导出
//     pretrained.bin，浏览器直接加载即可
// ============================================================

import { NiedieBrain } from "./brain.js";
import { writeFileSync, readFileSync, existsSync } from "fs";

const epochs = parseInt(process.argv[2] || "4", 10);
const outFile = process.argv[3] || "pretrained.bin";
const continueFrom = process.argv[4] || null;

const brain = new NiedieBrain();

// 可选：从现有权重继续训练（会沿用旧词表，适合微调；扩词表需从头训练）
if (continueFrom && existsSync(continueFrom)) {
  const data = readFileSync(continueFrom, "utf8");
  if (brain.deserializeBinary(data)) {
    console.log(`已加载现有权重「${continueFrom}」继续训练（沿用旧词表）`);
  } else {
    console.warn("现有权重加载失败，改为从头训练");
  }
} else {
  console.log("从头训练（重建词表，默认 1500 字，学完整回复）");
}

const start = Date.now();
let lastLog = 0;

await brain.train(null, epochs, (progress, loss, epoch, totalEpochs) => {
  const now = Date.now();
  // 每 10 秒打印一次进度，避免刷屏
  if (now - lastLog > 10000 || progress >= 1.0) {
    lastLog = now;
    const elapsedMin = ((now - start) / 60000).toFixed(1);
    console.log(
      `[epoch ${epoch}/${totalEpochs}] loss=${loss.toFixed(4)}  progress=${(progress * 100).toFixed(1)}%  已用 ${elapsedMin} 分钟`
    );
  }
  return true;
});

const elapsedSec = ((Date.now() - start) / 1000).toFixed(0);
console.log(`\n训练完成，bestLoss=${brain.bestLoss.toFixed(4)}，总耗时 ${elapsedSec} 秒`);

// 导出权重
const serialized = brain.serializeBinary();
writeFileSync(outFile, serialized, "utf8");
console.log(`✅ 权重已导出到 ${outFile}（${(serialized.length / 1024 / 1024).toFixed(2)} MB）`);
