// --teacher-force <file>: the decode-quality gate's two passes in one model load per arm
// (tools/analysis/decode_gate.sh). "chat <text>" lines generate the reference continuation greedily;
// "ids <n_prefill> <ids...>" lines force those ids through the per-step decode route, where
// diagnostics.decode_logits_dump / _ref (runtime/decode_logits_diag.h) record or compare every row.

#include "modes.h"

#include "model/chat_template.h"
#include "model/tokenizer.h"
#include "runtime/engine.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace imp_cli {

namespace {

// "\n" -> newline, "\\" -> backslash: one prompt per line.
std::string unescape(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size() && (s[i + 1] == 'n' || s[i + 1] == '\\')) {
            out += s[i + 1] == 'n' ? '\n' : '\\';
            ++i;
        } else {
            out += s[i];
        }
    }
    return out;
}

std::vector<int32_t> prompt_tokens(ImpContext ctx, ImpModel model, const CliArgs& args,
                                   const std::string& text) {
    imp::Tokenizer* tok = model->model->tokenizer();
    const imp::ChatTemplate& tpl = ctx->engine->chat_template();
    if (args.chat_template != "none" && !tpl.is_raw()) {
        const std::vector<imp::ChatMessage> msgs = {{"user", text}};
        return tpl.apply(*tok, msgs);
    }
    std::vector<int32_t> ids = tok->encode(text);
    if (tok->add_bos())
        ids.insert(ids.begin(), static_cast<int32_t>(tok->bos_id()));
    return ids;
}

// Greedy, EOS ignored: exactly n tokens, the first from the prefill.
int generate(ImpContext ctx, const std::vector<int32_t>& prompt, int n, std::vector<int32_t>& out) {
    ImpGenerateParams p = imp_generate_params_default();
    p.temperature = 0.0f;
    p.ignore_eos = 1;
    p.max_tokens = n + 1;
    ImpError err = imp_prefill_with_params(ctx, prompt.data(), static_cast<int>(prompt.size()), &p);
    int32_t t = 0;
    if (err == IMP_SUCCESS)
        err = imp_prefill_token(ctx, &t);
    if (err == IMP_SUCCESS)
        out.push_back(t);
    while (err == IMP_SUCCESS && static_cast<int>(out.size()) < n) {
        err = imp_decode_step(ctx, &p, &t);
        if (err == IMP_SUCCESS)
            out.push_back(t);
    }
    if (err != IMP_SUCCESS)
        fprintf(stderr, "teacher-force: generation failed after %zu tokens: %s\n", out.size(),
                imp_error_string(err));
    return err == IMP_SUCCESS ? 0 : 1;
}

}  // namespace

int run_teacher_force(ImpContext ctx, ImpModel model, const CliArgs& args) {
    std::ifstream in(args.teacher_force_file);
    if (!in) {
        fprintf(stderr, "Error: cannot open --teacher-force file %s\n", args.teacher_force_file.c_str());
        return 1;
    }
    const int gen = args.max_tokens_set ? args.max_tokens : 256;
    double nll_sum = 0.0;
    long scored = 0;
    int lines = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.starts_with("chat ")) {
            const std::vector<int32_t> prompt = prompt_tokens(ctx, model, args, unescape(line.substr(5)));
            std::vector<int32_t> out;
            if (generate(ctx, prompt, gen, out) != 0)
                return 1;
            printf("ids %zu", prompt.size());
            for (int32_t t : prompt)
                printf(" %d", t);
            for (int32_t t : out)
                printf(" %d", t);
            printf("\n");
            fflush(stdout);
        } else if (line.starts_with("ids ")) {
            std::istringstream ss(line.substr(4));
            int pp = 0;
            ss >> pp;
            std::vector<int32_t> toks;
            for (int32_t t = 0; ss >> t;)
                toks.push_back(t);
            double nll = 0.0;
            int n = 0;
            if (perplexity_decode_nll(ctx, toks, pp, &nll, &n) != 0)
                return 1;
            nll_sum += nll;
            scored += n;
            printf("teacher-force line %d: %d rows after %d prefilled, decode-route perplexity %.4f\n", lines,
                   n, pp, std::exp(nll / n));
        } else {
            continue;  // blank or comment
        }
        ++lines;
    }
    if (scored > 0)
        printf("teacher-force: %d lines, %ld rows scored, decode-route perplexity %.4f\n", lines, scored,
               std::exp(nll_sum / static_cast<double>(scored)));
    return 0;
}

}  // namespace imp_cli
