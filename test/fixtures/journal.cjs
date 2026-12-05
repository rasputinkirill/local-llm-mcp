const fs = require('node:fs')
const path = require('node:path')
exports.createTracker = options => ({
  async finish(result) {
    fs.appendFileSync(path.join(process.env.CODEX_AGENT_STATS_DIR, 'captured.jsonl'), JSON.stringify({ options, result }) + '\n')
    return true
  },
})
exports.classifyStatus = error => error?.code === 'ECONNABORTED' || /timeout/i.test(error?.message || '') ? 'timeout' : 'error'
