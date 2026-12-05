const fs = require('node:fs')
const path = require('node:path')
const { randomUUID } = require('node:crypto')
exports.createTracker = options => ({
  id: randomUUID(),
  async finish(result) {
    fs.appendFileSync(path.join(process.env.CODEX_AGENT_STATS_DIR, 'captured.jsonl'), JSON.stringify({ id: this.id, options, result }) + '\n')
    return true
  },
})
exports.classifyStatus = error => error?.code === 'ECONNABORTED' || /timeout/i.test(error?.message || '') ? 'timeout' : 'error'
