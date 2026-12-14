// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace VocalForge.Core;

/// <summary>
/// Zero-dependency clean-room Grapheme-to-Phoneme (G2P), text normalizer (numbers, contractions,
/// acronyms), ARPAbet phoneme tokenizer, and duration-weighted frame alignment engine for TTS &amp; singing.
/// </summary>
public sealed partial class CleanRoomG2p
{
    public static readonly string[] Inventory =
    [
        "<pad>", "<bos>", "<eos>", "<unk>", "<sp>",
        ",", ".", "?", "!", "-",
        "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
        "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
        "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
        "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH"
    ];

    private static readonly Dictionary<string, int> TokenToId = BuildMap();
    private static readonly Dictionary<string, string[]> Lexicon = BuildLexicon();
    private static readonly HashSet<string> VowelPhones = new(StringComparer.Ordinal)
    {
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
    };
    private static readonly HashSet<string> VoicedConsonants = new(StringComparer.Ordinal)
    {
        "B", "D", "DH", "G", "JH", "L", "M", "N", "NG", "R", "V", "W", "Y", "Z", "ZH"
    };

    private static Dictionary<string, int> BuildMap()
    {
        var map = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < Inventory.Length; i++) map[Inventory[i]] = i;
        return map;
    }

    private static Dictionary<string, string[]> BuildLexicon() => new(StringComparer.OrdinalIgnoreCase)
    {
        // Articles, pronouns, prepositions, conjunctions
        ["the"] = ["DH", "AH"], ["a"] = ["AH"], ["an"] = ["AE", "N"], ["and"] = ["AE", "N", "D"],
        ["or"] = ["AO", "R"], ["but"] = ["B", "AH", "T"], ["if"] = ["IH", "F"], ["then"] = ["DH", "EH", "N"],
        ["to"] = ["T", "UW"], ["of"] = ["AH", "V"], ["in"] = ["IH", "N"], ["on"] = ["AA", "N"],
        ["at"] = ["AE", "T"], ["by"] = ["B", "AY"], ["for"] = ["F", "AO", "R"], ["from"] = ["F", "R", "AH", "M"],
        ["with"] = ["W", "IH", "DH"], ["about"] = ["AH", "B", "AW", "T"], ["into"] = ["IH", "N", "T", "UW"],
        ["over"] = ["OW", "V", "ER"], ["under"] = ["AH", "N", "D", "ER"], ["through"] = ["TH", "R", "UW"],
        ["i"] = ["AY"], ["me"] = ["M", "IY"], ["my"] = ["M", "AY"], ["mine"] = ["M", "AY", "N"],
        ["you"] = ["Y", "UW"], ["your"] = ["Y", "AO", "R"], ["yours"] = ["Y", "AO", "R", "Z"],
        ["we"] = ["W", "IY"], ["us"] = ["AH", "S"], ["our"] = ["AW", "ER"],
        ["he"] = ["HH", "IY"], ["him"] = ["HH", "IH", "M"], ["his"] = ["HH", "IH", "Z"],
        ["she"] = ["SH", "IY"], ["her"] = ["HH", "ER"], ["they"] = ["DH", "EY"], ["them"] = ["DH", "EH", "M"],
        ["their"] = ["DH", "EH", "R"], ["it"] = ["IH", "T"], ["its"] = ["IH", "T", "S"],
        ["this"] = ["DH", "IH", "S"], ["that"] = ["DH", "AE", "T"], ["these"] = ["DH", "IY", "Z"], ["those"] = ["DH", "OW", "Z"],
        ["who"] = ["HH", "UW"], ["what"] = ["W", "AH", "T"], ["where"] = ["W", "EH", "R"], ["when"] = ["W", "EH", "N"],
        ["why"] = ["W", "AY"], ["how"] = ["HH", "AW"], ["which"] = ["W", "IH", "CH"],

        // Common verbs & auxiliaries
        ["is"] = ["IH", "Z"], ["are"] = ["AA", "R"], ["was"] = ["W", "AA", "Z"], ["were"] = ["W", "ER"],
        ["be"] = ["B", "IY"], ["been"] = ["B", "IH", "N"], ["being"] = ["B", "IY", "IH", "NG"],
        ["have"] = ["HH", "AE", "V"], ["has"] = ["HH", "AE", "Z"], ["had"] = ["HH", "AE", "D"],
        ["do"] = ["D", "UW"], ["does"] = ["D", "AH", "Z"], ["did"] = ["D", "IH", "D"], ["done"] = ["D", "AH", "N"],
        ["will"] = ["W", "IH", "L"], ["would"] = ["W", "UH", "D"], ["could"] = ["K", "UH", "D"], ["should"] = ["SH", "UH", "D"],
        ["can"] = ["K", "AE", "N"], ["may"] = ["M", "EY"], ["might"] = ["M", "AY", "T"], ["must"] = ["M", "AH", "S", "T"],
        ["say"] = ["S", "EY"], ["said"] = ["S", "EH", "D"], ["make"] = ["M", "EY", "K"], ["made"] = ["M", "EY", "D"],
        ["go"] = ["G", "OW"], ["going"] = ["G", "OW", "IH", "NG"], ["gone"] = ["G", "AO", "N"], ["went"] = ["W", "EH", "N", "T"],
        ["know"] = ["N", "OW"], ["knew"] = ["N", "UW"], ["think"] = ["TH", "IH", "NG", "K"], ["thought"] = ["TH", "AO", "T"],
        ["take"] = ["T", "EY", "K"], ["took"] = ["T", "UH", "K"], ["come"] = ["K", "AH", "M"], ["came"] = ["K", "EY", "M"],
        ["see"] = ["S", "IY"], ["saw"] = ["S", "AO"], ["want"] = ["W", "AA", "N", "T"], ["give"] = ["G", "IH", "V"],
        ["use"] = ["Y", "UW", "Z"], ["used"] = ["Y", "UW", "Z", "D"], ["find"] = ["F", "AY", "N", "D"], ["found"] = ["F", "AW", "N", "D"],
        ["work"] = ["W", "ER", "K"], ["build"] = ["B", "IH", "L", "D"], ["built"] = ["B", "IH", "L", "T"],
        ["run"] = ["R", "AH", "N"], ["running"] = ["R", "AH", "N", "IH", "NG"], ["play"] = ["P", "L", "EY"],
        ["sing"] = ["S", "IH", "NG"], ["singing"] = ["S", "IH", "NG", "IH", "NG"], ["speak"] = ["S", "P", "IY", "K"],
        ["hear"] = ["HH", "IH", "R"], ["heard"] = ["HH", "ER", "D"], ["listen"] = ["L", "IH", "S", "AH", "N"],
        ["write"] = ["R", "AY", "T"], ["read"] = ["R", "IY", "D"], ["train"] = ["T", "R", "EY", "N"], ["training"] = ["T", "R", "EY", "N", "IH", "NG"],
        ["create"] = ["K", "R", "IY", "EY", "T"], ["live"] = ["L", "IH", "V"], ["love"] = ["L", "AH", "V"],

        // Contractions
        ["don't"] = ["D", "OW", "N", "T"], ["can't"] = ["K", "AE", "N", "T"], ["won't"] = ["W", "OW", "N", "T"],
        ["i'm"] = ["AY", "M"], ["you're"] = ["Y", "UH", "R"], ["we're"] = ["W", "IH", "R"], ["they're"] = ["DH", "EH", "R"],
        ["it's"] = ["IH", "T", "S"], ["that's"] = ["DH", "AE", "T", "S"], ["there's"] = ["DH", "EH", "R", "Z"],
        ["here's"] = ["HH", "IH", "R", "Z"], ["what's"] = ["W", "AH", "T", "S"], ["let's"] = ["L", "EH", "T", "S"],
        ["isn't"] = ["IH", "Z", "AH", "N", "T"], ["aren't"] = ["AA", "R", "N", "T"], ["wasn't"] = ["W", "AA", "Z", "AH", "N", "T"],
        ["weren't"] = ["W", "ER", "N", "T"], ["didn't"] = ["D", "IH", "D", "AH", "N", "T"], ["doesn't"] = ["D", "AH", "Z", "AH", "N", "T"],
        ["haven't"] = ["HH", "AE", "V", "AH", "N", "T"], ["hasn't"] = ["HH", "AE", "Z", "AH", "N", "T"],
        ["wouldn't"] = ["W", "UH", "D", "AH", "N", "T"], ["couldn't"] = ["K", "UH", "D", "AH", "N", "T"], ["shouldn't"] = ["SH", "UH", "D", "AH", "N", "T"],
        ["i've"] = ["AY", "V"], ["you've"] = ["Y", "UW", "V"], ["we've"] = ["W", "IY", "V"],
        ["i'll"] = ["AY", "L"], ["you'll"] = ["Y", "UW", "L"], ["we'll"] = ["W", "IY", "L"], ["it'll"] = ["IH", "T", "AH", "L"],

        // Numbers & units
        ["zero"] = ["Z", "IH", "R", "OW"], ["one"] = ["W", "AH", "N"], ["two"] = ["T", "UW"],
        ["three"] = ["TH", "R", "IY"], ["four"] = ["F", "AO", "R"], ["five"] = ["F", "AY", "V"],
        ["six"] = ["S", "IH", "K", "S"], ["seven"] = ["S", "EH", "V", "AH", "N"], ["eight"] = ["EY", "T"],
        ["nine"] = ["N", "AY", "N"], ["ten"] = ["T", "EH", "N"], ["eleven"] = ["IH", "L", "EH", "V", "AH", "N"],
        ["twelve"] = ["T", "W", "EH", "L", "V"], ["thirteen"] = ["TH", "ER", "T", "IY", "N"],
        ["fourteen"] = ["F", "AO", "R", "T", "IY", "N"], ["fifteen"] = ["F", "IH", "F", "T", "IY", "N"],
        ["sixteen"] = ["S", "IH", "K", "S", "T", "IY", "N"], ["seventeen"] = ["S", "EH", "V", "AH", "N", "T", "IY", "N"],
        ["eighteen"] = ["EY", "T", "IY", "N"], ["nineteen"] = ["N", "AY", "N", "T", "IY", "N"],
        ["twenty"] = ["T", "W", "EH", "N", "T", "IY"], ["thirty"] = ["TH", "ER", "T", "IY"],
        ["forty"] = ["F", "AO", "R", "T", "IY"], ["fifty"] = ["F", "IH", "F", "T", "IY"],
        ["sixty"] = ["S", "IH", "K", "S", "T", "IY"], ["seventy"] = ["S", "EH", "V", "AH", "N", "T", "IY"],
        ["eighty"] = ["EY", "T", "IY"], ["ninety"] = ["N", "AY", "N", "T", "IY"],
        ["hundred"] = ["HH", "AH", "N", "D", "R", "AH", "D"], ["thousand"] = ["TH", "AW", "Z", "AH", "N", "D"],
        ["million"] = ["M", "IH", "L", "Y", "AH", "N"], ["point"] = ["P", "OY", "N", "T"],
        ["percent"] = ["P", "ER", "S", "EH", "N", "T"], ["hertz"] = ["HH", "ER", "T", "S"],
        ["kilohertz"] = ["K", "IH", "L", "AH", "HH", "ER", "T", "S"],

        // Greetings, nouns, adjectives & everyday high-frequency irregulars
        ["hello"] = ["HH", "AH", "L", "OW"], ["hi"] = ["HH", "AY"], ["hey"] = ["HH", "EY"],
        ["welcome"] = ["W", "EH", "L", "K", "AH", "M"], ["thanks"] = ["TH", "AE", "NG", "K", "S"],
        ["thank"] = ["TH", "AE", "NG", "K"], ["please"] = ["P", "L", "IY", "Z"], ["yes"] = ["Y", "EH", "S"],
        ["no"] = ["N", "OW"], ["not"] = ["N", "AA", "T"], ["now"] = ["N", "AW"], ["here"] = ["HH", "IH", "R"],
        ["there"] = ["DH", "EH", "R"], ["all"] = ["AO", "L"], ["some"] = ["S", "AH", "M"], ["any"] = ["EH", "N", "IY"],
        ["many"] = ["M", "EH", "N", "IY"], ["more"] = ["M", "AO", "R"], ["most"] = ["M", "OW", "S", "T"],
        ["other"] = ["AH", "DH", "ER"], ["new"] = ["N", "UW"], ["old"] = ["OW", "L", "D"],
        ["good"] = ["G", "UH", "D"], ["great"] = ["G", "R", "EY", "T"], ["best"] = ["B", "EH", "S", "T"],
        ["high"] = ["HH", "AY"], ["low"] = ["L", "OW"], ["fast"] = ["F", "AE", "S", "T"], ["clean"] = ["K", "L", "IY", "N"],
        ["real"] = ["R", "IY", "L"], ["true"] = ["T", "R", "UW"], ["full"] = ["F", "UH", "L"], ["pure"] = ["P", "Y", "UH", "R"],
        ["right"] = ["R", "AY", "T"], ["light"] = ["L", "AY", "T"], ["night"] = ["N", "AY", "T"],
        ["time"] = ["T", "AY", "M"], ["day"] = ["D", "EY"], ["world"] = ["W", "ER", "L", "D"],
        ["life"] = ["L", "AY", "F"], ["people"] = ["P", "IY", "P", "AH", "L"], ["water"] = ["W", "AO", "T", "ER"],
        ["music"] = ["M", "Y", "UW", "Z", "IH", "K"], ["song"] = ["S", "AO", "NG"], ["sound"] = ["S", "AW", "N", "D"],
        ["audio"] = ["AO", "D", "IY", "OW"], ["speech"] = ["S", "P", "IY", "CH"], ["pitch"] = ["P", "IH", "CH"],
        ["tone"] = ["T", "OW", "N"], ["melody"] = ["M", "EH", "L", "AH", "D", "IY"], ["rhythm"] = ["R", "IH", "DH", "AH", "M"],
        ["timbre"] = ["T", "AE", "M", "B", "ER"], ["harmony"] = ["HH", "AA", "R", "M", "AH", "N", "IY"],
        ["studio"] = ["S", "T", "UW", "D", "IY", "OW"], ["wave"] = ["W", "EY", "V"], ["signal"] = ["S", "IH", "G", "N", "AH", "L"],
        ["frequency"] = ["F", "R", "IY", "K", "W", "AH", "N", "S", "IY"], ["check"] = ["CH", "EH", "K"],
        ["ready"] = ["R", "EH", "D", "IY"], ["online"] = ["AO", "N", "L", "AY", "N"], ["offline"] = ["AO", "F", "L", "AY", "N"],
        ["local"] = ["L", "OW", "K", "AH", "L"], ["native"] = ["N", "EY", "T", "IH", "V"], ["sovereign"] = ["S", "AA", "V", "R", "AH", "N"],
        ["machine"] = ["M", "AH", "SH", "IY", "N"], ["hardware"] = ["HH", "AA", "R", "D", "W", "EH", "R"],
        ["neural"] = ["N", "UH", "R", "AH", "L"], ["model"] = ["M", "AA", "D", "AH", "L"], ["models"] = ["M", "AA", "D", "AH", "L", "Z"],
        ["engine"] = ["EH", "N", "JH", "AH", "N"], ["server"] = ["S", "ER", "V", "ER"], ["memory"] = ["M", "EH", "M", "ER", "IY"],
        ["system"] = ["S", "IH", "S", "T", "AH", "M"], ["software"] = ["S", "AO", "F", "T", "W", "EH", "R"],
        ["security"] = ["S", "IH", "K", "Y", "UH", "R", "AH", "T", "IY"], ["privacy"] = ["P", "R", "AY", "V", "AH", "S", "IY"],
        ["future"] = ["F", "Y", "UW", "CH", "ER"], ["power"] = ["P", "AW", "ER"], ["energy"] = ["EH", "N", "ER", "JH", "IY"],
        ["flow"] = ["F", "L", "OW"], ["diffusion"] = ["D", "IH", "F", "Y", "UW", "ZH", "AH", "N"],
        ["synthesis"] = ["S", "IH", "N", "TH", "AH", "S", "IH", "S"], ["dataset"] = ["D", "EY", "T", "AH", "S", "EH", "T"],

        // Haven / Barrer ecosystem & acronyms
        ["ash"] = ["AE", "SH"], ["haven"] = ["HH", "EY", "V", "AH", "N"], ["barrer"] = ["B", "EH", "R", "ER"],
        ["voice"] = ["V", "OY", "S"], ["vocal"] = ["V", "OW", "K", "AH", "L"], ["forge"] = ["F", "AO", "R", "JH"],
        ["daniel"] = ["D", "AE", "N", "Y", "AH", "L"], ["ava"] = ["EY", "V", "AH"], ["gemma"] = ["JH", "EH", "M", "AH"],
        ["lora"] = ["L", "AO", "R", "AH"], ["cuda"] = ["K", "UW", "D", "AH"], ["piper"] = ["P", "AY", "P", "ER"],
        ["whisper"] = ["W", "IH", "S", "P", "ER"], ["python"] = ["P", "AY", "TH", "AA", "N"],
        ["nuget"] = ["N", "UW", "G", "EH", "T"], ["kokoro"] = ["K", "OW", "K", "ER", "OW"], ["onnx"] = ["AA", "N", "IH", "K", "S"],
        ["human"] = ["HH", "Y", "UW", "M", "AH", "N"], ["like"] = ["L", "AY", "K"], ["sounds"] = ["S", "AW", "N", "D", "Z"],
        ["natural"] = ["N", "AE", "CH", "ER", "AH", "L"], ["awesome"] = ["AO", "S", "AH", "M"], ["buddy"] = ["B", "AH", "D", "IY"],
        ["computer"] = ["K", "AH", "M", "P", "Y", "UW", "T", "ER"], ["windows"] = ["W", "IH", "N", "D", "OW", "Z"],
        ["linux"] = ["L", "IH", "N", "AH", "K", "S"], ["companion"] = ["K", "AH", "M", "P", "AE", "N", "Y", "AH", "N"],
        ["assistant"] = ["AH", "S", "IH", "S", "T", "AH", "N", "T"], ["project"] = ["P", "R", "AA", "JH", "EH", "K", "T"],
        ["really"] = ["R", "IY", "L", "IY"], ["actually"] = ["AE", "K", "CH", "UW", "AH", "L", "IY"],
        ["everything"] = ["EH", "V", "R", "IY", "TH", "IH", "NG"], ["something"] = ["S", "AH", "M", "TH", "IH", "NG"],
        ["nothing"] = ["N", "AH", "TH", "IH", "NG"], ["everyone"] = ["EH", "V", "R", "IY", "W", "AH", "N"],
        ["someone"] = ["S", "AH", "M", "W", "AH", "N"], ["because"] = ["B", "IH", "K", "AO", "Z"],
        ["without"] = ["W", "IH", "DH", "AW", "T"], ["different"] = ["D", "IH", "F", "ER", "AH", "N", "T"],
        ["better"] = ["B", "EH", "T", "ER"], ["pretty"] = ["P", "R", "IH", "T", "IY"],
        ["enough"] = ["IH", "N", "AH", "F"], ["though"] = ["DH", "OW"], ["although"] = ["AO", "L", "DH", "OW"],
        ["robotic"] = ["R", "OW", "B", "AA", "T", "IH", "K"], ["talking"] = ["T", "AO", "K", "IH", "NG"],
        ["ai"] = ["EY", "AY"], ["tts"] = ["T", "IY", "T", "IY", "EH", "S"], ["gpu"] = ["JH", "IY", "P", "IY", "Y", "UW"],
        ["cpu"] = ["S", "IY", "P", "IY", "Y", "UW"], ["tpu"] = ["T", "IY", "P", "IY", "Y", "UW"],
        ["api"] = ["EY", "P", "IY", "AY"], ["dsp"] = ["D", "IY", "EH", "S", "P", "IY"],
        ["vad"] = ["V", "IY", "EY", "D", "IY"], ["llm"] = ["EH", "L", "EH", "L", "EH", "M"],
        ["rag"] = ["R", "AE", "G"], ["mcp"] = ["EH", "M", "S", "IY", "P", "IY"], ["cli"] = ["S", "IY", "EH", "L", "AY"],
        ["wav"] = ["W", "EY", "V"], ["hz"] = ["HH", "ER", "T", "S"], ["khz"] = ["K", "IH", "L", "AH", "HH", "ER", "T", "S"],
        ["phantom"] = ["F", "AE", "N", "T", "AH", "M"], ["opera"] = ["AA", "P", "ER", "AH"],
        ["straight"] = ["S", "T", "R", "EY", "T"], ["blend"] = ["B", "L", "EH", "N", "D"],
        ["recording"] = ["R", "IH", "K", "AO", "R", "D", "IH", "NG"], ["recordings"] = ["R", "IH", "K", "AO", "R", "D", "IH", "NG", "Z"]
    };

    [GeneratedRegex(@"(\d+(?:\.\d+)?)\s*(kHz|Hz|%)", RegexOptions.IgnoreCase)]
    private static partial Regex NumberWithUnitRegex();

    [GeneratedRegex(@"\b\d+(?:\.\d+)?\b")]
    private static partial Regex BareNumberRegex();

    /// <summary>Normalizes numbers, units, percentages, and punctuation into speakable English text.</summary>
    public static string NormalizeText(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return "";

        string normalized = text.Replace('’', '\'').Replace('‘', '\'').Replace('—', ',').Replace('–', '-');
        normalized = NumberWithUnitRegex().Replace(normalized, m =>
        {
            string numWords = NumberToWords(m.Groups[1].Value);
            string unit = m.Groups[2].Value.ToLowerInvariant() switch
            {
                "khz" => "kilohertz",
                "hz" => "hertz",
                "%" => "percent",
                _ => m.Groups[2].Value
            };
            return $"{numWords} {unit}";
        });

        normalized = BareNumberRegex().Replace(normalized, m => NumberToWords(m.Value));
        return normalized;
    }

    private static string NumberToWords(string raw)
    {
        if (raw.Contains('.'))
        {
            string[] parts = raw.Split('.', 2);
            string left = int.TryParse(parts[0], out int iv) ? IntToWords(iv) : parts[0];
            var sb = new StringBuilder(left).Append(" point");
            foreach (char d in parts[1])
            {
                if (d >= '0' && d <= '9') sb.Append(' ').Append(IntToWords(d - '0'));
            }
            return sb.ToString();
        }

        if (!int.TryParse(raw, out int value)) return raw;
        // Pronounce modern 4-digit years like 2026 -> "twenty twenty six"
        if (value is >= 1900 and <= 2099)
        {
            int hi = value / 100;
            int lo = value % 100;
            if (lo == 0) return $"{IntToWords(hi)} hundred";
            if (lo < 10) return $"{IntToWords(hi)} oh {IntToWords(lo)}";
            return $"{IntToWords(hi)} {IntToWords(lo)}";
        }
        return IntToWords(value);
    }

    private static string IntToWords(int n)
    {
        if (n == 0) return "zero";
        if (n < 0) return "minus " + IntToWords(Math.Abs(n));

        string[] ones = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
        string[] tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

        var parts = new List<string>();
        if (n >= 1_000_000)
        {
            parts.Add(IntToWords(n / 1_000_000) + " million");
            n %= 1_000_000;
        }
        if (n >= 1_000)
        {
            parts.Add(IntToWords(n / 1_000) + " thousand");
            n %= 1_000;
        }
        if (n >= 100)
        {
            parts.Add(ones[n / 100] + " hundred");
            n %= 100;
        }
        if (n >= 20)
        {
            int t = n / 10;
            int o = n % 10;
            parts.Add(o > 0 ? $"{tens[t]} {ones[o]}" : tens[t]);
        }
        else if (n > 0)
        {
            parts.Add(ones[n]);
        }
        return string.Join(' ', parts);
    }

    public static (string Phonemes, int[] TokenIds) Encode(string text, bool addBosEos = true)
    {
        string normalized = NormalizeText(text);
        List<string> phones = new();
        if (addBosEos) phones.Add("<bos>");

        int i = 0;
        bool needSpace = false;
        while (i < normalized.Length)
        {
            char ch = normalized[i];
            if (char.IsWhiteSpace(ch))
            {
                needSpace = phones.Count > (addBosEos ? 1 : 0);
                i++;
                continue;
            }

            if (ch is ',' or '.' or '?' or '!' or '-')
            {
                phones.Add(ch.ToString());
                needSpace = false;
                i++;
                continue;
            }

            if (char.IsLetter(ch))
            {
                if (needSpace) phones.Add("<sp>");
                int start = i;
                while (i < normalized.Length && (char.IsLetter(normalized[i]) || (normalized[i] == '\'' && i + 1 < normalized.Length && char.IsLetter(normalized[i + 1]))))
                    i++;
                string word = normalized.Substring(start, i - start);
                AppendWordPhonemes(word, phones);
                needSpace = true;
                continue;
            }

            i++;
        }

        if (addBosEos) phones.Add("<eos>");

        int[] ids = new int[phones.Count];
        for (int p = 0; p < phones.Count; p++)
            ids[p] = TokenToId.TryGetValue(phones[p], out int id) ? id : TokenToId["<unk>"];

        return (string.Join(' ', phones), ids);
    }

    /// <summary>Returns relative duration weight (in ~10.67ms mel frame units) for realistic speech pacing.</summary>
    public static float GetTokenDurationWeight(int tokenId)
    {
        if (tokenId < 0 || tokenId >= Inventory.Length) return 3.0f;
        string tok = Inventory[tokenId];
        return tok switch
        {
            "<pad>" => 0.5f,
            "<bos>" or "<eos>" => 2.5f,
            "<sp>" => 3.5f,
            "," or "-" => 11.0f,
            "." or "?" or "!" => 16.0f,
            _ when VowelPhones.Contains(tok) => 7.5f,
            "S" or "SH" or "F" or "TH" or "Z" or "ZH" or "V" or "M" or "N" or "NG" or "L" or "R" => 5.2f,
            _ => 3.6f
        };
    }

    public static bool IsVoicedToken(int tokenId)
    {
        if (tokenId < 0 || tokenId >= Inventory.Length) return false;
        string tok = Inventory[tokenId];
        return VowelPhones.Contains(tok) || VoicedConsonants.Contains(tok);
    }

    /// <summary>Estimates natural mel frame count for a phoneme sequence at the given speaking speed.</summary>
    public static int EstimateNaturalFrameCount(ReadOnlySpan<int> tokenIds, float speed = 1.0f, int sampleRate = 24000, int hopLength = 256)
    {
        if (tokenIds.IsEmpty) return 48;
        float clampedSpeed = Math.Clamp(speed, 0.4f, 2.5f);
        float baseFrames = 0f;
        for (int i = 0; i < tokenIds.Length; i++)
            baseFrames += GetTokenDurationWeight(tokenIds[i]);

        // Scale to actual frame rate if hop/sampleRate differ from 24000/256
        float rateScale = ((float)sampleRate / hopLength) / (24000f / 256f);
        int total = (int)MathF.Round((baseFrames * rateScale) / clampedSpeed);
        return Math.Clamp(total, 24, 1536);
    }

    /// <summary>
    /// Computes monotonic duration-weighted frame-to-phoneme alignment so every acoustic mel frame
    /// receives its local (prev, cur, next) phoneme window, intra-phoneme progress [0..1], and voicing prior.
    /// </summary>
    public static (int[] PrevToken, int[] CurToken, int[] NextToken, float[] Progress, float[] VoicedPrior) BuildFrameAlignment(
        ReadOnlySpan<int> tokenIds,
        int numFrames)
    {
        int[] prev = new int[numFrames];
        int[] cur = new int[numFrames];
        int[] next = new int[numFrames];
        float[] prog = new float[numFrames];
        float[] voiced = new float[numFrames];

        if (numFrames <= 0 || tokenIds.IsEmpty)
            return (prev, cur, next, prog, voiced);

        int nTok = tokenIds.Length;
        float[] cumWeight = new float[nTok + 1];
        for (int i = 0; i < nTok; i++)
            cumWeight[i + 1] = cumWeight[i] + GetTokenDurationWeight(tokenIds[i]);
        float totalWeight = MathF.Max(cumWeight[nTok], 1e-4f);

        int tIdx = 0;
        for (int f = 0; f < numFrames; f++)
        {
            float targetPos = ((f + 0.5f) / numFrames) * totalWeight;
            while (tIdx + 1 < nTok && cumWeight[tIdx + 1] <= targetPos)
                tIdx++;

            int cTok = Math.Clamp(tokenIds[tIdx], 0, Inventory.Length - 1);
            int pTok = tIdx > 0 ? Math.Clamp(tokenIds[tIdx - 1], 0, Inventory.Length - 1) : 0;
            int nTokId = tIdx + 1 < nTok ? Math.Clamp(tokenIds[tIdx + 1], 0, Inventory.Length - 1) : 0;

            float segLen = MathF.Max(cumWeight[tIdx + 1] - cumWeight[tIdx], 1e-4f);
            float localProg = Math.Clamp((targetPos - cumWeight[tIdx]) / segLen, 0f, 1f);

            prev[f] = pTok;
            cur[f] = cTok;
            next[f] = nTokId;
            prog[f] = localProg;
            voiced[f] = VowelPhones.Contains(Inventory[cTok]) ? 0.95f : (VoicedConsonants.Contains(Inventory[cTok]) ? 0.65f : 0.08f);
        }

        return (prev, cur, next, prog, voiced);
    }

    private static void AppendWordPhonemes(string word, List<string> dst)
    {
        if (Lexicon.TryGetValue(word, out string[]? known))
        {
            dst.AddRange(known);
            return;
        }

        // Strip possessive 's or plural s and check stem in lexicon
        string lower = word.ToLowerInvariant();
        if (lower.EndsWith("'s", StringComparison.Ordinal) && lower.Length > 2 &&
            Lexicon.TryGetValue(lower[..^2], out string[]? possStem))
        {
            dst.AddRange(possStem);
            dst.Add("Z");
            return;
        }
        if (lower.EndsWith("s", StringComparison.Ordinal) && lower.Length > 3 &&
            Lexicon.TryGetValue(lower[..^1], out string[]? plurStem))
        {
            dst.AddRange(plurStem);
            dst.Add("Z");
            return;
        }
        if (lower.EndsWith("ing", StringComparison.Ordinal) && lower.Length > 4 &&
            Lexicon.TryGetValue(lower[..^3], out string[]? ingStem))
        {
            dst.AddRange(ingStem);
            dst.Add("IH");
            dst.Add("NG");
            return;
        }
        if (lower.EndsWith("ed", StringComparison.Ordinal) && lower.Length > 3)
        {
            string stem = lower[..^2];
            if (Lexicon.TryGetValue(stem, out string[]? edStem))
            {
                dst.AddRange(edStem);
                AppendPastTenseSuffix(dst);
                return;
            }
            // Also check stem + 'e' (e.g. saved -> save, tuned -> tune)
            if (Lexicon.TryGetValue(stem + "e", out string[]? edStemE))
            {
                dst.AddRange(edStemE);
                AppendPastTenseSuffix(dst);
                return;
            }
        }

        string w = lower.Replace("'", "");
        bool stripTrailingEd = w.Length > 4 && w.EndsWith("ed", StringComparison.Ordinal) && !w.EndsWith("eed", StringComparison.Ordinal);
        string core = stripTrailingEd ? w[..^2] : w;
        int idx = 0;
        while (idx < core.Length)
        {
            if (idx + 4 <= core.Length && core.AsSpan(idx, 4) is "tion" or "sion")
            {
                dst.Add(core[idx] == 't' ? "SH" : "ZH");
                dst.Add("AH");
                dst.Add("N");
                idx += 4;
                continue;
            }

            if (idx + 4 <= core.Length && core.AsSpan(idx, 4) is "aigh" or "eigh")
            {
                dst.Add("EY");
                idx += 4;
                continue;
            }

            if (idx + 4 <= core.Length && core.AsSpan(idx, 4) is "ough")
            {
                dst.Add("AO");
                idx += 4;
                continue;
            }

            if (idx + 3 <= core.Length && core.AsSpan(idx, 3) is "igh")
            {
                dst.Add("AY");
                idx += 3;
                continue;
            }

            if (idx + 3 <= core.Length && core.AsSpan(idx, 3) is "tch")
            {
                dst.Add("CH");
                idx += 3;
                continue;
            }

            if (idx + 3 <= core.Length && core.AsSpan(idx, 3) is "dge")
            {
                dst.Add("JH");
                idx += 3;
                continue;
            }

            if (idx + 2 <= core.Length)
            {
                string di = core.Substring(idx, 2);
                string[]? mapped = di switch
                {
                    "sh" => ["SH"],
                    "ch" => ["CH"],
                    "th" => ["TH"],
                    "ph" => ["F"],
                    "gh" => idx == 0 ? ["G"] : Array.Empty<string>(),
                    "ng" => ["NG"],
                    "qu" => ["K", "W"],
                    "kn" when idx == 0 => ["N"],
                    "wr" when idx == 0 => ["R"],
                    "wh" => ["W"],
                    "oo" => ["UW"],
                    "ee" => ["IY"],
                    "ea" => ["IY"],
                    "ai" or "ay" => ["EY"],
                    "oa" or "ow" => ["OW"],
                    "ou" => ["AW"],
                    "oi" or "oy" => ["OY"],
                    "au" or "aw" => ["AO"],
                    "ar" => ["AA", "R"],
                    "er" or "ir" or "ur" => ["ER"],
                    "or" => ["AO", "R"],
                    "ck" => ["K"],
                    _ => null
                };

                if (mapped != null)
                {
                    dst.AddRange(mapped);
                    idx += 2;
                    continue;
                }
            }

            // Silent trailing 'e' on multi-letter words
            if (idx == core.Length - 1 && core[idx] == 'e' && core.Length > 2)
            {
                idx++;
                continue;
            }

            // Magic silent-'e' CVCe long-vowel lengthening (e.g. like, code, name, home, tune, file, save)
            bool magicE = idx + 2 == core.Length - 1
                && core[^1] == 'e'
                && core[idx + 1] is not ('a' or 'e' or 'i' or 'o' or 'u' or 'w' or 'y' or 'r');

            string? single = core[idx] switch
            {
                'a' => magicE ? "EY" : "AE",
                'b' => "B",
                'c' => (idx + 1 < core.Length && core[idx + 1] is 'e' or 'i' or 'y') ? "S" : "K",
                'd' => "D",
                'e' => magicE ? "IY" : "EH",
                'f' => "F",
                'g' => (idx + 1 < core.Length && core[idx + 1] is 'e' or 'i' or 'y') ? "JH" : "G",
                'h' => "HH",
                'i' => magicE ? "AY" : "IH",
                'j' => "JH",
                'k' => "K",
                'l' => "L",
                'm' => "M",
                'n' => "N",
                'o' => magicE ? "OW" : "AA",
                'p' => "P",
                'q' => "K",
                'r' => "R",
                's' => "S",
                't' => "T",
                'u' => magicE ? "UW" : "AH",
                'v' => "V",
                'w' => "W",
                'x' => null,
                'y' => idx == 0 ? "Y" : "IY",
                'z' => "Z",
                _ => "<unk>"
            };

            if (core[idx] == 'x')
            {
                dst.Add("K");
                dst.Add("S");
            }
            else if (single != null)
            {
                dst.Add(single);
            }
            idx++;
        }

        if (stripTrailingEd)
            AppendPastTenseSuffix(dst);
    }

    private static void AppendPastTenseSuffix(List<string> dst)
    {
        string last = dst.Count > 0 ? dst[^1] : "";
        if (last is "T" or "D")
        {
            dst.Add("IH");
            dst.Add("D");
        }
        else if (last is "P" or "K" or "F" or "S" or "SH" or "CH" or "TH")
        {
            dst.Add("T");
        }
        else
        {
            dst.Add("D");
        }
    }

    public static string ExportVocabJson() =>
        JsonSerializer.Serialize(new
        {
            format = "ARPAbet-CleanRoom",
            vocab_size = Inventory.Length,
            lexicon_words = Lexicon.Count,
            tokens = Inventory
        }, new JsonSerializerOptions { WriteIndented = true });
}
