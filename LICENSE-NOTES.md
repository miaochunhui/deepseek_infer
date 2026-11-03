# 许可与再分发说明（LICENSE-NOTES）

- **上游代码**：`deepseek-ai/DeepInfer`（及 `vendor/` 下 DeepEP-Ascend / DeepGEMM-Ascend / DeepSelect / FlashMLA）
  的著作权与许可以其各自仓库为准；本仓以 **patch 形式**记录改动，不复制上游源码的完整分发。
  使用前请自行 clone 上游并遵守其许可证。
- **模型权重**：DeepSeek-V4.1-Flash 权重（约 510GB）**不在本仓**、不随仓分发；请通过官方发布渠道获取并遵守其模型许可。
- **本仓内容**：部署脚本、补丁、配置模板、基准 JSON 与文档可自由用于复现与评估；引用时请注明本仓地址与上游 commit。
- **无凭据**：本仓不含任何 token / password / 私钥 / 内网凭据；如有发现请开 issue。
