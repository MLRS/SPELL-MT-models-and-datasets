import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

import json
from typing import Dict, List, Tuple

import re
import unicodedata

# SECTION rewrite

def unescape_edit_text(text: str) -> str:
    return text.replace("%5B", "[").replace("%5D", "]").replace("%25", "%")

class SubwordEdit:
    def __init__(self, subword: str, raw_subword: str, edit: str):
        self.subword = subword
        self.raw_subword = raw_subword
        self.edit = edit

    def apply(self, subword: str) -> str:
        # Keep
        if self.edit == "K":
            return subword

        # Appends
        if self.edit.startswith("KA"):
            return self._apply_append(subword, keep=True)

        if self.edit.startswith("DA"):
            return self._apply_append(subword, keep=False)

        # Handle other char-level edits
        _subword = subword.replace("##", "")
        char_edits = re.findall(r"I_\[.*?\]+|A_\[.*?\]+|R_\[.*?\]+|K\*|D\*|.", self.edit)
        edited_subword = self._apply_char_edits(_subword, char_edits)

        # Handle subwords with prefix "##"
        return "##" + edited_subword if "##" in subword else edited_subword

    def _apply_append(self, subword: str, keep: bool = True) -> str:
        """
        Helper method to handle append edits ('KA' or 'DA').
        """
        ops = re.findall(r"A_\[.*?\]+", self.edit)
        inserts = [unescape_edit_text(re.sub(r"A_\[(.*?)\]", r"\1", op)) for op in ops]
        return subword + " " + " ".join(inserts) if keep else "".join(inserts)

    def _apply_char_edits(self, subword: str, char_edits: List[str]) -> str:
        """
        Apply character-level edits to the word piece (wp).
        """
        edited_subword = ""
        idx = 0

        for i, char_edit in enumerate(char_edits):
            if char_edit == "K":  # Keep
                edited_subword += subword[idx]
                idx += 1

            elif char_edit == "D":  # Delete
                idx += 1

            elif char_edit.startswith("I"):  # Insert
                edited_subword += unescape_edit_text(re.sub(r"I_\[(.*?)\]", r"\1", char_edit))

            elif char_edit.startswith("A"):  # Append
                text = unescape_edit_text(re.sub(r"A_\[(.*?)\]", r"\1", char_edit))
                edited_subword += " " + text if i else text + " "

            elif char_edit == "K*":  # Keep and handle remaining edits
                chars_to_keep = self._apply_keep_star("".join(subword[idx:]), char_edits, i + 1)
                idx += len(chars_to_keep)  # Adjust the index after applying K*
                edited_subword += chars_to_keep

            elif char_edit == "D*":
                idx += self._apply_delete_star("".join(subword[idx:]), char_edits, i + 1)

            elif char_edit.startswith("R"):  # Replace
                edited_subword += unescape_edit_text(re.sub(r"R_\[(.*?)\]", r"\1", char_edit))
                idx += 1

        return edited_subword

    def _apply_keep_star(self, subword: str, char_edits: List[str], edit_idx: int) -> str:
        """
        Handle special case of 'K*' if it appears in the beggining of an edit
        """
        remaining_edits = char_edits[edit_idx:]
        inserts = [x for x in remaining_edits if (x.startswith("I") or x.startswith("A"))]

        if len(inserts) == len(remaining_edits):  # if all inserts, add everything
            return "".join(subword[:])

        else:  # if not, then add up to the first non-insert edit
            return "".join(subword[: -(len(remaining_edits) - len(inserts))])

    def _apply_delete_star(self, subword: str, char_edits: List[str], edit_idx: int) -> int:
        remaining_edits = char_edits[edit_idx:]
        inserts_replaces = [x for x in remaining_edits if (x.startswith("I") or x.startswith("A"))]

        if len(inserts_replaces) == len(remaining_edits):  # if all inserts/replaces, delete everything
            return len(subword)

        else:  # if not, then delete up to the first K edit
            return len(subword[: -(len(remaining_edits) - len(inserts_replaces))])

    def is_applicable(self, subword: str) -> bool:
        _subword = subword.replace("##", "")
        char_edits = re.findall(r"I_\[.*?\]+|A_\[.*?\]+|R_\[.*?\]+|K\*|D\*|.", self.edit)
        char_edits_wo_append_merge = [
            e for e in char_edits if (not e.startswith("A") and not e.startswith("M") and not e.startswith("I"))
        ]

        if self.edit == "K" or self.edit.startswith("KA"):
            return True

        # if the number of subwords is less than the edits (without A or M), the edit isn't applicable
        if len(_subword) < len(char_edits_wo_append_merge):
            return False

        idx = 0

        for i, edit in enumerate(char_edits_wo_append_merge):
            if edit.startswith("R") or edit in ["K", "D"]:
                idx += 1

            elif edit in ["K*", "D*"]:  # we need to advance idx until we reach the edit
                if i == len(char_edits_wo_append_merge) - 1:
                    idx += len(_subword[idx:])
                    break

                idx = len(_subword[: -len(char_edits_wo_append_merge[i + 1 :])])

        # if we haven't passed over all subwords, the edit isn't applicable
        if idx < len(_subword):
            return False

        return True

    def __repr__(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def to_json_str(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    def to_dict(self) -> dict:
        return {"subword": self.subword, "raw_subword": self.raw_subword, "edit": self.edit}


def resolve_merges(sent: List[str], edits: List[str]) -> List[str]:
    _sent = []
    assert len(sent) == len(edits)
    for subword, edit in zip(sent, edits):
        if edit.startswith("M"):
            if len(_sent) > 0:
                _sent[-1] = _sent[-1] + subword
            else:
                _sent.append(subword)
        else:
            _sent.append(subword)
    return _sent


def detokenize_sent(sent: List[str]) -> str:
    detokenize_sent = []
    for subword in sent:
        if subword.startswith("##"):
            if len(detokenize_sent) > 0:
                detokenize_sent[-1] = detokenize_sent[-1] + subword.replace("##", "")
            else:
                detokenize_sent = [subword.replace("##", "")]
        else:
            detokenize_sent.append(subword)

    return " ".join(detokenize_sent)


def rewrite(
    subwords: List[List[str]], edits: List[List[str]]
) -> Tuple[List[str], List[List[str]], List[Dict[str, str]]]:
    assert len(subwords) == len(edits)

    rewritten_sents = []
    rewritten_sents_merge = []
    non_app_edits = []

    for i, (sent_subwords, sent_edits) in enumerate(zip(subwords, edits)):
        if len(sent_subwords) != len(sent_edits):
            # In case the predicted edits are less then the subwords
            # because of truncation, add keeps
            assert len(sent_subwords) > len(sent_edits)
            sent_edits += ["K*"] * (len(sent_subwords) - len(sent_edits))

        # assert len(sent_subwords) == len(sent_edits)
        rewritten_sent = []

        for subword, edit in zip(sent_subwords, sent_edits):
            edit = SubwordEdit(subword=subword, raw_subword=subword, edit=edit)

            if edit.is_applicable(subword):
                rewritten_subword = edit.apply(subword)
                rewritten_sent.append(rewritten_subword)
            else:
                non_app_edits.append({"subword": subword, "edit": edit.to_json_str()})
                rewritten_sent.append(subword)

        rewritten_sents_merge.append(resolve_merges(rewritten_sent, sent_edits))
        rewritten_sents.append(rewritten_sent)

    detok_rewritten_sents = [detokenize_sent(sent) for sent in rewritten_sents_merge]
    return detok_rewritten_sents, rewritten_sents, non_app_edits

# SECTION normalize_text

def normalize_text(text: str) -> str:
    # normalize dashes
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    # normalize single quotes / apostrophes
    text = re.sub(r"[\u2018\u2019\u201A\u201B\u0060\u00B4]", "'", text)
    # normalize double quotes
    text = re.sub(r"[\u201C\u201D\u201E\u201F]", '"', text)
    # Replace the unicode ellipsis character (\u2026) pattern with three standard periods
    text = re.sub(r"…", "...", text)
    # replace any sequence of 1 or more whitespace characters with a single space
    text = re.sub(r"\s+", " ", text)
    # Filter out harmful hidden Unicode categories
    # 'Co' -> Private Use
    # 'Cc' -> Control characters
    # 'Cf' -> Format characters
    excluded_categories = {"Co", "Cc", "Cf"}
    clean_chars = "".join(c for c in text if unicodedata.category(c) not in excluded_categories)
    # Convert compatibility characters to standard ones
    normalized = unicodedata.normalize("NFKC", clean_chars)

    return normalized.strip().lstrip()

class GECPipeline:
    def __init__(self, repo_id: str = "MLRS/spell-mt-unified", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id, use_fast=False)
        self.model = AutoModelForTokenClassification.from_pretrained(repo_id).to(self.device)
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def __call__(self, text: str) -> str:
        text = normalize_text(text)
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)

        with torch.no_grad():
            pred_ids = self.model(**inputs).logits.argmax(dim=-1)[0].tolist()

        # Drop [CLS] and [SEP]
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[1:-1]
        edits = [self.id2label[i] for i in pred_ids[1:-1]]

        detok, _, _ = rewrite(subwords=[tokens], edits=[edits])
        return normalize_text(detok[0])

if __name__ == "__main__":
    pipe = GECPipeline()
    print(pipe("Jina jisimni Albert")) 