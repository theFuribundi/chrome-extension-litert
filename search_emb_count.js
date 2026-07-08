import fs from 'fs';

const content = fs.readFileSync('sidepanel.js', 'utf8');
const lines = content.split('\n');
let startLine = -1;
lines.forEach((line, idx) => {
  if (line.includes('Generating semantic embeddings') || line.includes('Embedded')) {
    console.log(`Line ${idx + 1}: ${line.trim()}`);
    if (startLine === -1) startLine = idx + 1;
  }
});
