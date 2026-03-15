import { Application } from './Game';

export { Application, Application as GameApplication };

(window as any).GameApplication = Application;
