const RFC3339_DATE_TIME_RE =
  /^(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(?:[Zz]|([+-])(\d{2}):(\d{2}))$/;

function isLeapYear(year: number): boolean {
  return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
}

function daysInMonth(year: number, month: number): number {
  switch (month) {
    case 1:
    case 3:
    case 5:
    case 7:
    case 8:
    case 10:
    case 12:
      return 31;
    case 4:
    case 6:
    case 9:
    case 11:
      return 30;
    case 2:
      return isLeapYear(year) ? 29 : 28;
    default:
      return 0;
  }
}

/**
 * Calendar-aware RFC 3339 section 5.6 date-time validator matching JSON Schema Draft-07
 * and ajv-formats:
 * - Accepts uppercase or lowercase 'T'/'t' and 'Z'/'z'
 * - Accepts arbitrary fractional second precision (1+ digits)
 * - Rejects invalid calendar dates (e.g. 2026-02-30, 2026-02-29) and bare dates (2026-12-31)
 * - Validates hour (00-23), minute (00-59), second (00-59 or UTC leap second 23:59:60), and offset
 */
export function isValidRfc3339DateTime(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const match = RFC3339_DATE_TIME_RE.exec(value);
  if (!match) return false;

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);
  const tzSign = match[8];
  const tzHour = match[9] !== undefined ? Number(match[9]) : 0;
  const tzMinute = match[10] !== undefined ? Number(match[10]) : 0;

  if (month < 1 || month > 12) return false;
  const maxDay = daysInMonth(year, month);
  if (day < 1 || day > maxDay) return false;

  if (hour < 0 || hour > 23) return false;
  if (minute < 0 || minute > 59) return false;
  if (tzHour < 0 || tzHour > 23 || tzMinute < 0 || tzMinute > 59) return false;

  if (second === 60) {
    // RFC 3339 section 5.7: leap second 60 is only valid at 23:59:60 UTC
    // on the last calendar day of a UTC month (after applying timezone offset).
    const offsetMinutes =
      tzSign === undefined
        ? 0
        : (tzSign === "+" ? 1 : -1) * (tzHour * 60 + tzMinute);
    const utcMs = Date.UTC(year, month - 1, day, hour, minute) - offsetMinutes * 60_000;
    const utcDate = new Date(utcMs);
    const utcYear = utcDate.getUTCFullYear();
    const utcMonth = utcDate.getUTCMonth() + 1;
    const utcDay = utcDate.getUTCDate();
    const utcHour = utcDate.getUTCHours();
    const utcMinute = utcDate.getUTCMinutes();
    return (
      utcHour === 23 &&
      utcMinute === 59 &&
      utcDay === daysInMonth(utcYear, utcMonth)
    );
  }

  return second >= 0 && second <= 59;
}

/**
 * Counts Unicode code points (Draft-07 string length semantics), not UTF-16 code units.
 */
export function unicodeCodePointLength(value: string): number {
  let count = 0;
  for (const _ of value) {
    count += 1;
  }
  return count;
}
