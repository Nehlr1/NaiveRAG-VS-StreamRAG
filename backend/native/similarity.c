/* Dot-product top-k over pre-normalised float32 vectors (cosine == dot).
 * ponytail: O(n*k) selection; heap only if corpus outgrows a few thousand chunks. */
#include <stdlib.h>

void top_k(const float *query, const float *matrix, int n, int dim, int k,
           int *out_idx) {
    float *scores = malloc((size_t)n * sizeof(float));
    if (!scores) { for (int i = 0; i < k; i++) out_idx[i] = -1; return; }
    for (int i = 0; i < n; i++) {
        const float *row = matrix + (size_t)i * (size_t)dim;
        float s = 0.0f;
        for (int j = 0; j < dim; j++) s += query[j] * row[j];
        scores[i] = s;
    }
    for (int sel = 0; sel < k; sel++) {
        int best = 0;
        float bestv = -2.0f; /* cosine floor is -1 */
        for (int i = 0; i < n; i++)
            if (scores[i] > bestv) { bestv = scores[i]; best = i; }
        out_idx[sel] = best;
        scores[best] = -2.0f;
    }
    free(scores);
}
