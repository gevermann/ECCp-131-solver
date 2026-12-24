export const SITE_URL = 'https://eccp131.org';
export const SITE_NAME = 'ECCp-131 Open Search';
export const OG_IMAGE = `${SITE_URL}/og-card.png`;
export const OG_IMAGE_ALT =
  'ECCp-131 Open Distributed GPU Search — 34.21 B/s RTX 5090 CUDA, Apple Metal, and Vulkan';
export const TWITTER_HANDLE = '@dadstrengthday';

export const AUTHOR = {
  name: 'Gunnar Evermann',
  aboutUrl: `${SITE_URL}/about`,
  personId: `${SITE_URL}/about#person`,
  dsdUrl: 'https://dadstrengthdaily.com',
  xUrl: 'https://x.com/dadstrengthday',
  threadsUrl: 'https://www.threads.com/@dailydadstrength',
  githubProfileUrl: 'https://github.com/gevermann',
  repoUrl: 'https://github.com/gevermann/ECCp-131-solver',
  toolkitUrl: 'https://github.com/gevermann/ecdlp-live-toolkit',
  contactEmail: 'contact@eccp131.org',
} as const;

export const PERSON_LD = {
  '@type': 'Person',
  '@id': AUTHOR.personId,
  name: AUTHOR.name,
  url: AUTHOR.aboutUrl,
  sameAs: [
    AUTHOR.dsdUrl,
    AUTHOR.xUrl,
    AUTHOR.threadsUrl,
    AUTHOR.githubProfileUrl,
  ],
};

export interface NavItem {
  label: string;
  href: string;
  key: 'home' | 'math' | 'gpu' | 'blog' | 'about';
}

export const NAV_ITEMS: NavItem[] = [
  { label: 'Live Search', href: '/', key: 'home' },
  { label: 'The Math', href: '/math', key: 'math' },
  { label: 'GPU Solver', href: '/gpu', key: 'gpu' },
  { label: 'Blog', href: '/blog', key: 'blog' },
  { label: 'About', href: '/about', key: 'about' },
];

export function formatUtcDate(date: Date): string {
  return date.toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    timeZone: 'UTC',
  });
}

export function isoDateOnly(date: Date): string {
  return date.toISOString().slice(0, 10);
}

export function countMarkdownWords(markdownBody: string | undefined): number {
  const cleaned = (markdownBody ?? '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\|[-:\s|]+\|/g, ' ')
    .replace(/[|*_`#>~]/g, ' ');
  return cleaned
    .trim()
    .split(/\s+/)
    .filter((tok) => /[A-Za-z0-9]/.test(tok)).length;
}

export function estimateReadingMinutes(markdownBody: string | undefined): number {
  const words = countMarkdownWords(markdownBody);
  return Math.max(1, Math.round(words / 220));
}
