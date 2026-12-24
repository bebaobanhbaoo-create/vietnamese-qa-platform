// Text handling shared by the index build (Node) and the Worker, so both tokenize identically.
export const fold = (s) =>
  String(s ?? "").toLowerCase().replace(/đ/g, "d").normalize("NFD").replace(/\p{M}/gu, "");

// Unaccented words plus adjacent pairs: pairs restore most of what dropping tone marks loses.
export function tokens(text) {
  const words = fold(text).match(/[a-z0-9]+/g) || [];
  return words.concat(words.slice(1).map((word, i) => `${words[i]}_${word}`));
}
