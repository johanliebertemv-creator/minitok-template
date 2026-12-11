"""Reproduce the corpus comparison; run `python -m partb.compare` from root."""
import json
from pathlib import Path
import tiktoken
from minitok.automata import build_token_dfa, scan
from minitok.bpe_from_scratch import train_bpe, encode, decode
from minitok.spec import load_spec

ROOT = Path(__file__).resolve().parents[1]

def main():
    text = (ROOT / 'partb/corpus.txt').read_text(encoding='utf-8')
    # One catch-all alternative per distinct corpus character. Earlier rules
    # group words and numbers, while this ensures punctuation/emoji coverage.
    literals = '|'.join('\\' + c for c in sorted(set(text)))
    data = {'tokens': [
        {'name':'WS','regex':'( |\t|\n)*','skip':True},
        {'name':'FLOAT','regex':'<digit>*.<digit>*','skip':False},
        {'name':'INT','regex':'<digit>*','skip':False},
        {'name':'IDENT','regex':'<letter>|<letter>(<letter>|<digit>|_)*','skip':False},
        {'name':'OTHER','regex':literals,'skip':False},
    ]}
    (ROOT/'partb/tokens.json').write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    spec = load_spec(json.dumps(data, ensure_ascii=False))
    dfa = build_token_dfa(spec)
    mini = scan(dfa, spec, text)
    enc = tiktoken.get_encoding('cl100k_base')
    ids = enc.encode(text)
    merges = train_bpe(text, 50)
    scratch = encode(text, merges)
    assert decode(scratch) == text
    cases = ['antidisestablishmentarianism','extraordinarily_unpredictable_optimization','1234567890','3.14159265','🚀','🧪','😊']
    result = {
        'corpus_utf8_bytes':len(text.encode('utf-8')), 'corpus_characters':len(text),
        'minitok':{'tokens_excluding_whitespace':len(mini),'token_classes':len(spec.tokens),'distinct_observed_lexemes':len({t.lexeme for t in mini})},
        'tiktoken':{'encoding':'cl100k_base','vocabulary_slots':enc.n_vocab,'tokens':len(ids),'distinct_observed_token_ids':len(set(ids))},
        'scratch_bpe':{'merge_count':len(merges),'initial_distinct_characters':len(set(text)),'final_distinct_observed_tokens':len(set(scratch)),'tokens':len(scratch),'first_10_merges':merges[:10]},
        'cases':{case:{'minitok':[t.lexeme for t in scan(dfa,spec,case)],'scratch_bpe':encode(case,merges),'tiktoken_ids':enc.encode(case),'tiktoken_token_bytes':[enc.decode_single_token_bytes(i).hex() for i in enc.encode(case)]} for case in cases}
    }
    out = json.dumps(result, indent=2, ensure_ascii=False)
    (ROOT/'partb/results.json').write_text(out+'\n',encoding='utf-8')
    print(out)
if __name__ == '__main__':
    main()
