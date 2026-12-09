// Conventional Commits: `тип: описание по-русски`, как в истории проекта.
// Правила заданы здесь, без extends, чтобы не ставить пакет с пресетом в корень.
export default {
  rules: {
    'type-enum': [
      2,
      'always',
      ['feat', 'fix', 'perf', 'refactor', 'docs', 'style', 'test', 'build', 'ci', 'chore', 'revert'],
    ],
    'type-case': [2, 'always', 'lower-case'],
    'type-empty': [2, 'never'],
    'subject-empty': [2, 'never'],
    'subject-full-stop': [2, 'never', '.'],
    'header-max-length': [2, 'always', 120],
    'body-leading-blank': [2, 'always'],
  },
};
