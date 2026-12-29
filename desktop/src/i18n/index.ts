import { createContext, useContext } from "react";
import { ru, type Dictionary } from "./ru";
import { en } from "./en";
import type { Session } from "../api";

export type Language = "ru" | "en";
export { type Dictionary };
export const languages: Record<Language, string> = { ru: "Русский", en: "English" };

export function locale(language: Language) {
  const t = language === "en" ? en : ru;
  const id = language === "en" ? "en-US" : "ru-RU";
  const time = new Intl.DateTimeFormat(id, { hour: "2-digit", minute: "2-digit" });
  const date = new Intl.DateTimeFormat(id, { dateStyle: "medium", timeStyle: "short" });
  const numbers = new Intl.NumberFormat(id, { maximumFractionDigits: 2 });
  const plurals = new Intl.PluralRules(id);
  return {
    t, language,
    time: (ts: number) => time.format(ts * 1000),
    date: (ts: number) => date.format(ts * 1000),
    number: (n: number) => numbers.format(n),
    count(n: number, forms: Dictionary["numberOfTasks"]) {
      const category = plurals.select(n) as keyof typeof forms;
      return numbers.format(n) + " " + (forms[category] || forms.other);
    },
    title: (s?: Session) => !s || s.title === "Chloe" ? t.newChat : s.title,
  };
}

export const Locale = createContext(locale("ru"));
export const useLocale = () => useContext(Locale);
