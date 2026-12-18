"""Read-only text screening; reports locations, never matched content."""
import argparse, json, re
from pathlib import Path
PATTERNS = {
 'conversational': r'\b(?:here (?:is|are) (?:your|the (?:updated|complete|revised)|a (?:complete|revised))|here you go|hope this helps|let me know if|as an AI|as a language model|certainly!|of course!|you asked (?:me|for)|your (?:updated|requested) (?:code|script)|I(?: have|\'ve) (?:updated|created|rewritten) (?:your|the code))\b',
 'additional_conversation': r"\b(?:here[’']s (?:your|the (?:updated|revised|complete))|happy to help|feel free to (?:ask|reach out)|as requested|copy and paste (?:this|the following)|I can (?:also|help you)|would you like me to|thanks for (?:sharing|providing)|great question)\b",
 'prompt_markup': r'(?i)\[/?INST\]|<<SYS>>|<\|(?:start_header_id|end_header_id|eot_id)\|>|^\s*```(?:python|bash|json)\s*$',
 'assistant_markers': r'(?im)^\s*(?:[#>*-]\s*)?(?:assistant|user|system prompt|human)\s*:|<\|(?:im_start|im_end|assistant|user)\|>',
 'model_mentions': r'\b(?:chatgpt|claude|copilot|openai|anthropic|gemini|large language model|LLM-generated)\b',
 'private_path': r'(?:/home/(?!user\b)[\w.-]+/|/Users/[\w.-]+/|[A-Z]:\\Users\\[^\\]+\\)',
 'credential_literal': r'(?i)\b(?:api[_-]?key|password|access[_-]?token|client[_-]?secret)\s*[:=]\s*[\"\'][^\"\'\s]{12,}[\"\']|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
 'historical_artifact': r'\b(?:RUN_REPORT\.json|SOURCE_HASHES\.json|epoch_manifest|checkpoint_sha256)\b',
 'excluded_scope': r'\b(?:H4|48h|48-hour|GEFS|streamlit|fastapi)\b',
}
SKIP={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules'}
def scan(root):
 findings=[]; unreadable=[]; count=0
 for p in sorted(root.rglob('*')):
  rel=p.relative_to(root)
  if any(x in SKIP for x in rel.parts) or not p.is_file(): continue
  if p.is_symlink(): unreadable.append(str(rel)); continue
  if rel.as_posix()=='tools/audit_release_text.py': continue
  try: s=p.read_bytes().decode('utf-8-sig')
  except (UnicodeError,OSError): unreadable.append(str(rel)); continue
  count+=1
  for i,line in enumerate(s.splitlines(),1):
   for name,pattern in PATTERNS.items():
    if re.search(pattern,line,re.I): findings.append(dict(file=rel.as_posix(),line=i,category=name))
 return dict(files_scanned=count,unreadable=unreadable,findings=findings)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument('--report',type=Path,required=True); args=ap.parse_args(); root=args.root.resolve(); out=args.report.resolve()
 if out.is_relative_to(root): ap.error('Report must be outside repository')
 result=scan(root); out.write_text(json.dumps(result,indent=2)+'\n'); print('Scanned',result['files_scanned'],'text files;',len(result['findings']),'candidate matches;',len(result['unreadable']),'unreadable files')
if __name__=='__main__': main()
