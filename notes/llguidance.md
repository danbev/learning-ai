## Low-Level Guidance (llguidance)
This is somewhat similar to grammars in llama.cpp but is more general. Both
operate prior to the sampling process and provide a way to modify the logits of
the LLM (the logits of the models vocabulary that have been predicted). The
grammars/llguidance then have the chance to modify the logits before the sampling
process takes place, effectivly being able to restrict/filter what the samplers
can choose from.

Github: https://github.com/guidance-ai/llguidance

### Background
When we use an LLM we sometimes want the output to follow specific rules or 
have a specific structure (like JSON as an example).

First there needs to be some way of defining the rules and for this a context-free
grammar is used. This is what defines the structure of the output.

The components involved in this process are:
* The context-free grammar (CFG) that defines the structure of the output.
* The tokenizer that the LLM uses.
* Token prefix which is the sequence of tokens already generated.
* Token mask which is a set of allowed next tokens that will keep the output valid.

This is something that happens before sampling and the purpose is to limit the
the tokens that the sampling process can choose from.
So llguidance looks at the the current prefix, the tokens generated thus far. 

1) The LLM generates logits for ALL tokens in its vocabulary for the next position
2) llguidance computes a mask of which tokens are grammatically valid in this position
3) The mask is applied to the logits, setting the probability of invalid tokens
to negative infinity.
4) The modified logits are then passed to the sampling process.


GBNF which is the default in llama.cpp is a character-level parser and not a
lexer.

### Lexeme
A lexeme is the smallest meaningful unit that a lexer recognises, it's a chunk
of text that matches a pattern, treated as a single atomic unit by the parser
above it.
Take:
```c++
int x = 18;
```
The lexer does not hand the parser individual characters like i, n, t etc. It
first groups them inte lexemes like:
```
int        KEYWORD
x          INDENTIFIER
=          EQUALS
18         NUMBER
;          SEMICOLON
```
The parser then works with those 5 tokens and not 13. For json this the lexemes
are things like:
```
{          LBRACE
"name"     STRING
:          COLON
18         NUMBER
true       BOOL
```
LLMs naturally aligh with lexemes and the model's tokenizer was trained on real
text so it tends to produce tokens like {, "name", 18 etc which are exactly
the JSON lexemes. GBNF has no concept of lexemes, it just sees character streams
like {, ", n, a, m, e, ", :, 1, 8 and it must walk the grammar rules at every
single character. llguidance sees {, "name", :, 42 and walks the parser rules
only four times.

So the default grammar in llama.cpp, which is GBNF will also just iterate over
the probabilites that the model produces (cur_p) that is
```c++
    llama_grammar_candidates candidates_grammar;
    candidates_grammar.reserve(cur_p->size);

    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token id      = cur_p->data[i].id;
        const std::string & piece = grammar.vocab->token_to_piece(id);

        if (grammar.vocab->is_eog(id)) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
        } else if (piece.empty() || piece[0] == 0) {
            cur_p->data[i].logit = -INFINITY;
        } else {
            candidates_decoded.push_back(decode_utf8(piece, grammar.partial_utf8));
            candidates_grammar.push_back({ i, candidates_decoded.back().first.data(), candidates_decoded.back().second, id });
        }
    }

    const auto rejects = llama_grammar_reject_candidates(grammar.rules, grammar.stacks, candidates_grammar);
    for (const auto & reject : rejects) {
        cur_p->data[reject.index].logit = -INFINITY;
    }
```
So this will look up call token_to_piece on each token id, and the decode it
as utf8 and then add it to the grammar candidates. After all probabilities have
been processed it will go through the candidates pushed and apply the grammar
rules and collect all the tokens that should be rejected, and it the sets those
probabilities to negative infinity. Keep in mind that cur_p is often just top k
or something, so the samplers have been applied.

If we compare this with llguidance it looks like this:
```c++
static void llama_sampler_llg_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (llama_sampler_llg *) smpl->ctx;
    if (ctx->grammar) {
        const uint32_t * mask = llg_matcher_get_mask(ctx->grammar);
        if (mask == nullptr) {
            if (llg_matcher_compute_mask(ctx->grammar) == 0) {
                mask = llg_matcher_get_mask(ctx->grammar);
            } else {
                LOG_ERR("llg error: %s\n", llg_matcher_get_error(ctx->grammar));
                llg_free_matcher(ctx->grammar);
                ctx->grammar = nullptr;
                return;
            }
        }
        // the mask is a bit mask for the vocabulary. So if we have 128000 tokens
        // in the vocab each being 32 integers, then we get 128000/32=4000. 
        for (size_t i = 0; i < cur_p->size; ++i) {
            auto token = cur_p->data[i].id;
            // token/32 give which uint32_t this token mask is in, and token%32
            // gives us the bit within it. If the bit is zero it is invalid
            // according to the grammar.
            if ((mask[token / 32] & (1 << (token % 32))) == 0) {
                cur_p->data[i].logit = -INFINITY;
            }
        }
    }
}
```
