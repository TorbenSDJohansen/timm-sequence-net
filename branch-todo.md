## TODO

- [x] Move greedy decoder (probably to decoders.py in utils) and perhaps add beam search.
- [ ] Consider adding folder classifiers in /models/ and move multihead, ctc, and seq2seq there.
- [x] Implement seq2seq classifier/TransformerDecoder.
- [ ] Implement ImageEncoder, preferable in some fashion that allows for both [BATCH, FEATURES, WIDTH, HEIGH] and [BATCH, FEATURES, SEQ] format (ViTs vs. convnets).
- [x] Abstract loss to a loss module (probably - could also use current and force pad ignore index when needed)
- [ ] Implement in engine and in train.
- [ ] For both CTC and Seq2Seq - implement in validate and predict! Not entirely triviel.
- [ ] Consider to abstract drop first/last element in forward pass in Seq2Seq models for easier job in engine.py
- [ ] Implement smoothing for Seq2Seq loss.