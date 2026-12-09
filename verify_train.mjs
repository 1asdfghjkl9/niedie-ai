// 验证泥巴大模型 v12 的离线应答能力（知识库长文本 + 兜底）
import { NiedieBrain } from "./brain.js";
import { readFileSync } from "fs";

const brain = new NiedieBrain();
const data = readFileSync("pretrained.bin", "utf8");
const ok = brain.deserializeBinary(data);
if (!ok) { console.error("权重加载失败"); process.exit(1); }
console.log("✅ 权重加载成功，vocabSize:", brain.vocabSize, " bestLoss:", brain.bestLoss.toFixed(4));

const prompts = [
  "用户：你好\n逆蝶：",
  "用户：给我详细讲讲人工智能的发展历史\n逆蝶：",
  "用户：写一段关于秋天的描写\n逆蝶：",
  "用户：介绍一下中国的四大发明\n逆蝶：",
  "用户：什么是深度学习\n逆蝶：",
  "用户：来个冷门问题测试兜底\n逆蝶：",
];

for (const p of prompts) {
  const r = brain.answer(p, 160, 0.7);
  console.log("\n===== PROMPT:", p.replace(/\n/g, " | ").slice(0, 40), "=====");
  console.log("【长度", r.length, "字】");
  console.log(r);
}
